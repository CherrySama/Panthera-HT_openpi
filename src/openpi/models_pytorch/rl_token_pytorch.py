"""Stage 1 compression of masked VLA features into continuous RL tokens."""

import dataclasses
import math

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812
from torch.utils.checkpoint import checkpoint


@dataclasses.dataclass(frozen=True)
class RLTokenConfig:
    num_rl_tokens: int = 1
    num_layers: int = 2
    embed_dim: int = 512
    input_dim: int = 2048
    mlp_ratio: float = 4.0
    num_heads: int = 8
    dropout_rate: float = 0.0

    def __post_init__(self):
        if self.num_rl_tokens < 1 or self.num_layers < 1:
            raise ValueError("num_rl_tokens and num_layers must be >= 1")
        if self.embed_dim <= 0 or self.input_dim <= 0 or int(self.embed_dim * self.mlp_ratio) < 1:
            raise ValueError("Embedding, input and hidden dimensions must be positive")
        if self.embed_dim % 2:
            raise ValueError("embed_dim must be even for sinusoidal PE")
        if self.num_heads <= 0 or self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by positive num_heads")

    @property
    def z_dim(self) -> int:
        return self.num_rl_tokens * self.embed_dim


def sinusoidal_pe_tensor(seq_len: int, d_embed: int) -> Tensor:
    position = torch.arange(seq_len, dtype=torch.float32)
    freq = torch.exp(torch.arange(0, d_embed, 2, dtype=torch.float32) * (-math.log(10000.0) / d_embed))
    phase = position[:, None] * freq
    return torch.cat([phase.sin(), phase.cos()], dim=-1)


class GeGLU(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 2 * hidden_dim)

    def forward(self, x):
        u, gate = self.proj(x).chunk(2, dim=-1)
        return u * F.gelu(gate)


class CrossAttentionLayer(nn.Module):
    def __init__(self, config: RLTokenConfig):
        super().__init__()
        dim = config.embed_dim
        hidden = int(dim * config.mlp_ratio)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, config.num_heads, dropout=config.dropout_rate, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, config.num_heads, dropout=config.dropout_rate, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.Dropout(config.dropout_rate),
            GeGLU(hidden),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, y, mask_kv=None):
        q = self.self_norm(x)
        x = x + self.self_attn(q, q, q, need_weights=False)[0]
        padding = None if mask_kv is None else ~mask_kv
        x = x + self.cross_attn(self.cross_norm(x), y, y, key_padding_mask=padding, need_weights=False)[0]
        return x + self.mlp(x)


class RLTokenEncoder(nn.Module):
    def __init__(self, config: RLTokenConfig, prefix_seq_len: int = 768):
        super().__init__()
        dim = config.embed_dim
        self.input_proj = nn.Linear(config.input_dim, dim) if dim != config.input_dim else None
        self.q_embed = nn.Parameter(sinusoidal_pe_tensor(config.num_rl_tokens, dim))
        self.y_pos_enc = nn.Parameter(sinusoidal_pe_tensor(prefix_seq_len, dim))
        self.layers = nn.ModuleList(CrossAttentionLayer(config) for _ in range(config.num_layers))

    def forward(self, prefix_embs: Tensor, mask: Tensor | None = None) -> Tensor:
        batch, length, _ = prefix_embs.shape
        if not 0 < length <= self.y_pos_enc.shape[0]:
            raise ValueError("Invalid prefix length")
        y = prefix_embs.float()
        if mask is not None:
            if mask.shape != (batch, length) or mask.dtype != torch.bool:
                raise ValueError("Expected boolean mask with shape [batch, prefix_length]")
            if not mask.any(dim=-1).all():
                raise ValueError("Each sample must have at least one valid prefix token in mask")
            # Invalid camera rows can attend to noisy suffix actions during joint training.
            y = torch.where(mask[..., None], y, 0.0)
        if self.input_proj is not None:
            y = self.input_proj(y)
        y = y + self.y_pos_enc[:length]
        x = self.q_embed.expand(batch, -1, -1)
        for layer in self.layers:
            x = layer(x, y, mask)
        return x


class RLTokenDecoder(nn.Module):
    def __init__(self, config: RLTokenConfig, prefix_seq_len: int = 768):
        super().__init__()
        dim = config.embed_dim
        self.q_embed = nn.Parameter(sinusoidal_pe_tensor(prefix_seq_len, dim))
        self.y_pos_enc = nn.Parameter(sinusoidal_pe_tensor(config.num_rl_tokens, dim))
        self.layers = nn.ModuleList(CrossAttentionLayer(config) for _ in range(config.num_layers))
        self.output_proj = nn.Linear(dim, config.input_dim) if dim != config.input_dim else None
        self.gradient_checkpointing = False

    def forward(self, rl_tokens: Tensor, target_seq_len: int | None = None) -> Tensor:
        length = self.q_embed.shape[0] if target_seq_len is None else target_seq_len
        if not 0 < length <= self.q_embed.shape[0]:
            raise ValueError("Invalid target_seq_len")
        x = self.q_embed[:length].expand(rl_tokens.shape[0], -1, -1)
        y = rl_tokens.float() + self.y_pos_enc
        for layer in self.layers:
            if self.training and self.gradient_checkpointing:
                x = checkpoint(layer, x, y, use_reentrant=False)
            else:
                x = layer(x, y)
        return x if self.output_proj is None else self.output_proj(x)


class RLTokenModelPytorch(nn.Module):
    def __init__(self, config: RLTokenConfig, prefix_seq_len: int = 768):
        super().__init__()
        self.config = config
        self.prefix_seq_len = prefix_seq_len
        self.encoder = RLTokenEncoder(config, prefix_seq_len)
        self.decoder = RLTokenDecoder(config, prefix_seq_len)
        self.float()

    def encode(self, prefix_embs: Tensor, mask: Tensor | None = None) -> Tensor:
        return self.encoder(prefix_embs, mask)

    def decode(self, rl_tokens: Tensor, target_seq_len: int | None = None) -> Tensor:
        return self.decoder(rl_tokens, target_seq_len)

    def loss(self, prefix_embs: Tensor, mask: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        target = prefix_embs.detach().float()
        tokens = self.encode(target, mask)
        recon = self.decode(tokens, target.shape[1])
        if mask is not None:
            # Select before subtraction so nonfinite padding cannot contaminate gradients.
            recon, target = recon[mask], target[mask]
        mse = F.mse_loss(recon, target)
        with torch.no_grad():
            cosine = F.cosine_similarity(recon, target, dim=-1).mean()
        return mse, {"mse": mse.detach(), "cosine_sim": cosine}

    def forward(self, prefix_embs: Tensor, mask: Tensor | None = None):
        return self.loss(prefix_embs, mask)
