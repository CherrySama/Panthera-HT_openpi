import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from openpi.training.config import get_config
from openpi.training.rlt_pytorch import load_rlt_pytorch_model
from scripts import eval_rlt_pytorch as evaluation
from scripts import merge_lora_checkpoint
from scripts import serve_rlt_policy as serving
from scripts import train_rlt_pytorch as trainer


@pytest.mark.parametrize("name", ["debug_rlt_pytorch", "debug_rlt_pytorch_joint"])
def test_train_resume_eval_serve(tmp_path, name, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = dataclasses.replace(get_config(name), checkpoint_base_dir=str(tmp_path), exp_name="test")
    trainer.train_loop(dataclasses.replace(config, num_train_steps=2))
    trainer.train_loop(dataclasses.replace(config, resume=True))
    for step in (2, 4):
        checkpoint = config.checkpoint_dir / str(step)
        for file in ("model.safetensors", "rlt_model.safetensors", "metadata.pt", "optimizer.pt", "rlt_config.json"):
            assert (checkpoint / file).is_file()
        assert json.loads((checkpoint / "rlt_config.json").read_text())["global_step"] == step
        optimizer = torch.load(checkpoint / "optimizer.pt", weights_only=True)
        assert len(optimizer["param_groups"]) == 1 + int(config.rlt_alpha)
        assert optimizer["state"][0]["step"] == step
        del optimizer
    checkpoint = config.checkpoint_dir / "4"
    if not config.rlt_alpha:
        assert (checkpoint / "model.safetensors").samefile(config.checkpoint_dir / "2/model.safetensors")
    evaluation.evaluate(config, checkpoint, tmp_path, num_samples=3, device="cpu")
    assert (tmp_path / "pca_2d.png").stat().st_size > 0
    report = json.loads((tmp_path / "reconstruction_metrics.json").read_text())
    assert report["num_samples"] == 3
    assert np.isfinite(report["explained_variance_mean"])

    vla, tokens, image_only = load_rlt_pytorch_model(config, checkpoint, "cpu")
    monkeypatch.setattr(vla, "sample_noise", lambda shape, device: torch.zeros(shape, device=device))
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    obs = {"state": np.arange(7, dtype=np.float32) + 3, "image": image, "wrist_image": image, "prompt": "test"}
    for shared in (True, False):
        model = serving.RLTInferenceModelPytorch(
            vla, tokens, image_only=image_only, shared_prefix_inference=shared, num_steps=2
        )
        policy = serving.RLTPolicyPytorch(model, config, checkpoint, action_dim=7, pad_batch=shared)
        assert policy.metadata["shared_prefix_inference"] == shared
        assert policy.infer({"batch": []}) == {"batch_results": []}
        single = policy.infer(obs)
        assert single["z_rl"].shape == (64,)
        assert single["ref_chunk"].shape == (50, 7)
        np.testing.assert_array_equal(single["proprio"], obs["state"])
        batch = policy.infer({"batch": [obs] * 3})
        assert batch["padded_size"] == (4 if shared else 3)
        assert len(batch["batch_results"]) == 3
        for key in ("z_rl", "proprio", "ref_chunk"):
            assert single[key].dtype == np.float32
            np.testing.assert_allclose(batch["batch_results"][0][key], single[key], atol=1e-5, rtol=0)


def test_metrics_exclude_invalid_rows():
    target = torch.tensor([[1.0, 2.0], [float("nan"), 0.0]])
    actual = evaluation.reconstruction_metrics(target, target * 2, torch.tensor([True, False]))
    torch.testing.assert_close(actual, torch.tensor([2.5, 1.5, 1.0, -9.0]))


def test_merged_lora_override_and_full_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    debug = get_config("debug_rlt_pytorch_joint")
    config = dataclasses.replace(
        debug,
        model=dataclasses.replace(debug.model, pytorch_lora_rank=4),
        rlt_image_only=False,
        rlt_vla_lr_scale=0.2,
        checkpoint_base_dir=str(tmp_path),
        exp_name="lora",
        num_train_steps=1,
        gradient_accumulation_steps=2,
    )
    trainer.train_loop(config)
    checkpoint = config.checkpoint_dir / "1"
    merged = tmp_path / "merged"
    merge_lora_checkpoint.export_checkpoint(checkpoint, merged, alpha=config.model.pytorch_lora_alpha)
    vla, tokens, image_only = load_rlt_pytorch_model(config, checkpoint, "cpu", merged / "model.safetensors")
    assert not image_only
    assert vla.config.pytorch_lora_rank == 0
    assert tokens.prefix_seq_len == 768 + config.model.max_token_len
    model = serving.RLTInferenceModelPytorch(vla, tokens, image_only=image_only, num_steps=1)
    policy = serving.RLTPolicyPytorch(model, config, checkpoint)
    policy.warmup()


def test_overwrite_guard_and_lr_scale_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    base_cfg = dataclasses.replace(
        get_config("debug_rlt_pytorch"),
        checkpoint_base_dir=str(tmp_path),
        exp_name="guard",
        num_train_steps=2,
        save_interval=2,
        log_interval=2,
    )
    trainer.train_loop(base_cfg)
    with pytest.raises(FileExistsError, match="already exists"):
        trainer.train_loop(base_cfg)
    trainer.train_loop(dataclasses.replace(base_cfg, overwrite=True))
    assert (base_cfg.checkpoint_dir / "2/rlt_model.safetensors").is_file()
    for bad_scale in (-0.1, float("nan")):
        with pytest.raises(ValueError, match="rlt_vla_lr_scale"):
            trainer.train_loop(dataclasses.replace(base_cfg, overwrite=True, rlt_vla_lr_scale=bad_scale))


def test_serve_rejects_missing_or_nonfinite_state_and_handles_repack_and_mixed_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = dataclasses.replace(
        get_config("debug_rlt_pytorch"), checkpoint_base_dir=str(tmp_path), exp_name="serve_guard", num_train_steps=1
    )
    trainer.train_loop(cfg)
    ckpt = cfg.checkpoint_dir / "1"
    vla, tokens, img_only = load_rlt_pytorch_model(cfg, ckpt, "cpu")
    model = serving.RLTInferenceModelPytorch(vla, tokens, image_only=img_only, num_steps=1)
    policy = serving.RLTPolicyPytorch(model, cfg, ckpt)
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    with pytest.raises(KeyError, match="state"):
        policy.infer({"image": img, "wrist_image": img, "prompt": "hi"})
    with pytest.raises(ValueError, match="finite"):
        policy.infer({"image": img, "wrist_image": img, "state": np.array([np.nan, 0.0], dtype=np.float32), "prompt": "hi"})

    # Verify LiberoInputs per-key mapping with mixed keys and --apply-repack + default_prompt
    panthera_cfg = get_config("rlt_pi05_panthera_lora_frozen")
    # Reuse dummy vla/tokens with panthera data transforms + checkpoint norm_stats
    stats_dir = ckpt / "assets" / "local/panthera_pillbottle"
    stats_dir.mkdir(parents=True, exist_ok=True)
    src_stats = Path("assets/pi05_panthera_lora/local/panthera_pillbottle/norm_stats.json")
    if src_stats.is_file():
        (stats_dir / "norm_stats.json").write_bytes(src_stats.read_bytes())
        repack_policy = serving.RLTPolicyPytorch(
            model, panthera_cfg, ckpt, default_prompt="pick bottle", apply_repack=True
        )
        repack_policy.warmup()
        direct_policy = serving.RLTPolicyPytorch(
            model, panthera_cfg, ckpt, default_prompt="pick bottle", apply_repack=False
        )
        mixed_obs = {
            "images": {"base_0_rgb": img, "left_wrist_0_rgb": img},
            "observation/state": np.zeros(7, dtype=np.float32),
        }
        out = direct_policy.infer(mixed_obs)
        assert out["z_rl"].shape == (64,)
        assert out["proprio"].shape == (7,)
        assert out["ref_chunk"].shape == (50, 7)


def test_eval_resolve_prefers_checkpoint_assets_and_supports_split(tmp_path):
    cfg = get_config("rlt_pi05_panthera_dagger_lora_frozen")
    ckpt = tmp_path / "2000"
    asset_file = ckpt / "assets" / "local/panthera_sim_real" / "norm_stats.json"
    asset_file.parent.mkdir(parents=True)
    asset_file.write_text("{}")
    resolved = evaluation._resolve_eval_config(cfg, ckpt, num_samples=16, split="validation")  # noqa: SLF001
    assert resolved.data.assets.assets_dir == str(ckpt / "assets")
    assert resolved.data.mixture.split == "validation"
    assert resolved.num_workers <= 2
