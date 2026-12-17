"""Shared model and dataset handling for PyTorch RLT training, evaluation and serving."""

import dataclasses
import json
import logging
from pathlib import Path

import jax
import safetensors.torch
import torch

from openpi.models import gemma
from openpi.models_pytorch import lora
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import infer_image_prefix_seq_len
from openpi.models_pytorch.rl_token_pytorch import RLTokenConfig
from openpi.models_pytorch.rl_token_pytorch import RLTokenModelPytorch


def token_config(config) -> RLTokenConfig:
    if config.rlt_num_tokens is None:
        raise ValueError("TrainConfig must set rlt_num_tokens (and RLT fields) for train_rlt_pytorch.py")
    width = gemma.get_config(config.model.paligemma_variant).width
    if config.rlt_input_dim is not None and config.rlt_input_dim != width:
        raise ValueError(f"rlt_input_dim must match PaliGemma width {width}")
    if config.rlt_num_layers is None or config.rlt_embed_dim is None:
        raise ValueError("Specify rlt_num_layers and rlt_embed_dim")
    return RLTokenConfig(config.rlt_num_tokens, config.rlt_num_layers, config.rlt_embed_dim, width)


def prefix_length(config):
    return infer_image_prefix_seq_len(config.model) + (0 if config.rlt_image_only else config.model.max_token_len)


def weight_file(path):
    path = Path(path)
    return path if path.suffix == ".safetensors" else path / "model.safetensors"


def load_vla(config, weights, device, *, training=False):
    precision = config.pytorch_training_precision if training else config.model.dtype
    model_cfg = dataclasses.replace(config.model, dtype=precision if device.type == "cuda" else "float32")
    if weights is not None:
        manifest = weights.parent / "export_manifest.json"
        if manifest.is_file():
            overrides = json.loads(manifest.read_text()).get("inference_model_overrides", {})
            if overrides.get("pytorch_lora_rank") == 0:
                model_cfg = dataclasses.replace(model_cfg, pytorch_lora_rank=0)
    model = PI0Pytorch(model_cfg)
    if weights is not None:
        logging.info("Loading PI0 weights from %s", weights)
        lora.load_training_weights(model, str(weights))
    if not training:
        model.paligemma_with_expert.to_bfloat16_for_selected_params(model_cfg.dtype)
        model.eval()
    return model.to(device)


def load_rlt_pytorch_model(config, checkpoint_dir, device, vla_weight_path=None):
    checkpoint = Path(checkpoint_dir)
    device = torch.device(device)
    settings = checkpoint / "rlt_config.json"
    if settings.is_file():
        saved = json.loads(settings.read_text())
        cfg = RLTokenConfig(**saved["rlt_config"])
        length = saved["prefix_seq_len"]
        image_only = saved["image_only"]
    else:
        cfg, length, image_only = token_config(config), prefix_length(config), config.rlt_image_only
    rlt = RLTokenModelPytorch(cfg, length)
    safetensors.torch.load_model(rlt, checkpoint / "rlt_model.safetensors")
    vla = load_vla(config, weight_file(vla_weight_path or checkpoint), device)
    return vla, rlt.to(device).eval(), image_only


def prepare_observation(observation, device, data_config):
    if data_config.repo_id == "fake":
        # FakeDataset initializes every boolean spec to zero, including all cameras.
        observation = observation.replace(
            image_masks={k: torch.ones_like(v) for k, v in observation.image_masks.items()},
            tokenized_prompt_mask=torch.ones_like(observation.tokenized_prompt_mask),
        )
    return jax.tree.map(lambda x: x.to(device, non_blocking=True), observation)
