import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors import safe_open
import torch

from openpi.training.config import get_config

spec = importlib.util.spec_from_file_location(
    "train_pytorch_checkpoint_target", Path(__file__).with_name("train_pytorch.py")
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_wall_clock_overrides_steps_but_keeps_final_save():
    cfg = SimpleNamespace(save_interval_seconds=3600, save_interval=2000, num_train_steps=4000)
    assert not m.checkpoint_due(2000, cfg, 100)
    assert not m.checkpoint_due(100, cfg, 3599.9)
    assert m.checkpoint_due(101, cfg, 3600)
    assert m.checkpoint_due(4000, cfg, 0)
    assert not m.checkpoint_due(0, cfg, 3600)
    cfg.save_interval_seconds = None
    assert m.checkpoint_due(2000, cfg)
    assert not m.checkpoint_due(1999, cfg, 7200)
    assert m.checkpoint_due(4000, cfg)


def test_checkpoint_atomic_save_includes_optimizer_and_metadata(tmp_path):
    cfg = dataclasses.replace(
        get_config("pi05_libero"),
        save_interval_seconds=3600,
        checkpoint_base_dir=str(tmp_path),
        exp_name="tiny",
        wandb_enabled=False,
    )
    model = torch.nn.Linear(2, 1)
    optim = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optim.step()
    dc = SimpleNamespace(norm_stats=None, asset_id=None)
    m.save_checkpoint(model, optim, 17, cfg, is_main=False, data_config=dc, force=True)
    assert not cfg.checkpoint_dir.exists()
    m.save_checkpoint(model, optim, 17, cfg, is_main=True, data_config=dc)
    assert not cfg.checkpoint_dir.exists()
    m.save_checkpoint(model, optim, 17, cfg, is_main=True, data_config=dc, force=True)
    saved = cfg.checkpoint_dir / "17"
    assert all((saved / name).is_file() for name in ["model.safetensors", "optimizer.pt", "metadata.pt"])
    assert not (cfg.checkpoint_dir / "tmp_17").exists()
    meta = torch.load(saved / "metadata.pt", weights_only=False)
    assert meta["global_step"] == 17
    assert meta["config"]["save_interval_seconds"] == 3600
    assert torch.load(saved / "optimizer.pt", weights_only=False)["state"]


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_checkpoint_interval(value):
    with pytest.raises(ValueError, match="finite and positive"):
        dataclasses.replace(get_config("pi05_libero"), save_interval_seconds=value)


def test_preprocess_two_camera_observation():
    cfg = get_config("pi05_panthera_sim_real_dagger_lora").model
    assert cfg.image_keys == ("base_0_rgb", "left_wrist_0_rgb")
    observation = SimpleNamespace(
        images={key: torch.zeros(1, 3, 224, 224) for key in cfg.image_keys},
        image_masks={},
        state=torch.zeros(1, 32),
        tokenized_prompt=None,
        tokenized_prompt_mask=None,
        token_ar_mask=None,
        token_loss_mask=None,
    )
    model = m.openpi.models_pytorch.pi0_pytorch.PI0Pytorch
    images, masks, *_ = model._preprocess_observation(SimpleNamespace(config=cfg), observation, train=False)  # noqa: SLF001
    assert len(images) == len(masks) == 2


@pytest.mark.parametrize("name", ["pi05_panthera_single_lora", "pi05_robotwin_fruit_v2_ae_full_freeze_siglip"])
def test_reject_jax_lora_and_freeze_filter(name):
    config = get_config(name)
    with pytest.raises(ValueError, match="pytorch_lora_rank and pytorch_lora_alpha"):
        m.openpi.models_pytorch.pi0_pytorch.validate_lora_config(config.model)
    with pytest.raises(ValueError, match="freeze_filter"):
        m.validate_training_config(config)


def test_pytorch_lora_config():
    cfg = get_config("pi05_libero")
    assert not cfg.model.pytorch_lora_train_heads
    model = dataclasses.replace(cfg.model, pytorch_lora_rank=16)
    m.openpi.models_pytorch.pi0_pytorch.validate_lora_config(model)
    m.validate_training_config(dataclasses.replace(cfg, model=model))
    with pytest.raises(ValueError, match="pytorch_lora_rank"):
        m.openpi.models_pytorch.pi0_pytorch.validate_lora_config(
            dataclasses.replace(cfg.model, action_expert_variant="gemma_300m_lora")
        )


@pytest.mark.parametrize("rank", [0, 2])
def test_lora_checkpoint_header(tmp_path, rank):
    cfg = get_config("pi05_libero")
    cfg = dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, pytorch_lora_rank=rank, pytorch_lora_alpha=6.0),
        checkpoint_base_dir=str(tmp_path),
        exp_name="header",
        wandb_enabled=False,
    )
    model = torch.nn.Linear(2, 1)
    m.save_checkpoint(
        model,
        torch.optim.AdamW(model.parameters()),
        7,
        cfg,
        is_main=True,
        data_config=SimpleNamespace(norm_stats=None),
        force=True,
    )
    with safe_open(cfg.checkpoint_dir / "7/model.safetensors", framework="pt") as handle:
        expected = {"pytorch_lora_rank": "2", "pytorch_lora_alpha": "6.0"} if rank else {}
        assert (handle.metadata() or {}) == expected
