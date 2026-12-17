import torch

from openpi.models.model import Observation
from openpi.models.pi0_config import Pi0Config
from openpi.models.pi0_config import RTCConfig
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import infer_image_prefix_seq_len
from openpi.models_pytorch.preprocessing_pytorch import IMAGE_KEYS
from openpi.models_pytorch.rl_token_pytorch import RLTokenConfig
from openpi.models_pytorch.rl_token_pytorch import RLTokenModelPytorch


def _fixture(rank=0):
    torch.manual_seed(42)
    cfg = Pi0Config(
        pi05=True,
        dtype="float32",
        pytorch_compile_mode=None,
        pytorch_image_augmentation=False,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        pytorch_lora_rank=rank,
        pytorch_rtc_config=RTCConfig(max_delay=3),
        action_horizon=5,
    )
    obs = Observation(
        images={k: torch.randn(1, 224, 224, 3) for k in IMAGE_KEYS},
        image_masks={k: torch.tensor([i < 2]) for i, k in enumerate(IMAGE_KEYS)},
        state=torch.randn(1, cfg.action_dim),
        tokenized_prompt=torch.arange(8)[None],
        tokenized_prompt_mask=torch.ones(1, 8, dtype=torch.bool),
    )
    return PI0Pytorch(cfg), obs, torch.randn(1, cfg.action_horizon, cfg.action_dim)


@torch.no_grad()
def test_prefix_consistency_and_rtc_sampling():
    model, obs, actions = _fixture()
    model.eval()
    features, mask = model.extract_prefix_embeddings(obs)
    assert mask.shape == (1, infer_image_prefix_seq_len(model.config))
    assert mask.sum() == 512
    noise = torch.randn_like(actions)
    kwargs = {"noise": noise, "time": torch.tensor([0.5]), "rtc_delays": torch.tensor([2])}
    losses, joint, joint_mask = model.forward_with_prefix(obs, actions, **kwargs)
    torch.testing.assert_close(losses, model(obs, actions, **kwargs))
    cache = model.prepare_prefix_for_inference(obs)
    assert torch.equal(mask, joint_mask)
    assert torch.equal(mask, cache.image_prefix_mask)
    for value in (joint, cache.image_prefix_out):
        assert (features[mask] - value[mask]).abs().max() < 1e-5
    for length in (0, 2):
        opts = {"noise": noise, "num_steps": 3, "prev_actions": actions, "prefix_len": length}
        direct = model.sample_actions("cpu", obs, **opts)
        cached = model.sample_actions_from_prefix_cache(cache, **opts)
        assert (direct - cached).abs().max() < 1e-5
        assert torch.equal(cached[:, :length], actions[:, :length])


def test_joint_lora_rtc_backward():
    model, obs, actions = _fixture(4)
    model.gradient_checkpointing_enable()
    rlt = RLTokenModelPytorch(RLTokenConfig(embed_dim=64, input_dim=64))
    losses, features, mask = model.forward_with_prefix(obs, actions, rtc_delays=torch.tensor([2]))
    loss, _ = rlt(features, mask)
    (loss + losses.mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in rlt.parameters())
    assert any(p.grad.abs().sum() > 0 for p in rlt.parameters())
    adapters = [p for name, p in model.named_parameters() if name.endswith("lora_B")]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in adapters)
    assert any(p.grad.abs().sum() > 0 for p in adapters)
    assert all(p.grad is None for name, p in model.named_parameters() if "lora_" not in name)
