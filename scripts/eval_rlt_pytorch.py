"""Measure reconstruction on valid prefix tokens and visualize RL tokens."""

import argparse
import dataclasses
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from openpi.training import config as _config
from openpi.training import data_loader
from openpi.training import rlt_pytorch as rlt


def reconstruction_metrics(target, recon, mask):
    """Compute per-example statistics without ever reducing over padded camera rows."""
    valid, prediction = target[mask], recon[mask]
    error = prediction - valid
    mse = error.square().mean()
    return torch.stack(
        [
            mse,
            error.abs().mean(),
            F.cosine_similarity(valid, prediction, dim=-1).mean(),
            1 - mse / valid.var(correction=0).clamp_min(1e-12),
        ]
    )


def _plot_pca(features, output_dir):
    centered = features - features.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    xy = u[:, :2] * s[:2]
    fig = Figure(figsize=(7, 5), layout="constrained")
    axes = fig.subplots()
    points = axes.scatter(*xy.T, c=np.arange(len(xy)), cmap="viridis")
    axes.set(title="RL token embeddings", xlabel="PC 1", ylabel="PC 2")
    fig.colorbar(points, ax=axes, label="Sample index")
    fig.savefig(output_dir / "pca_2d.png", dpi=150)


def _resolve_eval_config(config, checkpoint_dir, *, num_samples, split=None, num_workers=None):
    data_factory = config.data
    if split is not None:
        if not hasattr(data_factory, "mixture"):
            raise ValueError(f"--split is only supported for mixture data configs, got {type(data_factory).__name__}")
        data_factory = dataclasses.replace(data_factory, mixture=dataclasses.replace(data_factory.mixture, split=split))
    ckpt_assets = Path(checkpoint_dir) / "assets"
    assets_cfg = getattr(data_factory, "assets", None)
    if ckpt_assets.is_dir() and assets_cfg is not None:
        asset_id = assets_cfg.asset_id or getattr(data_factory, "repo_id", None)
        if asset_id and (ckpt_assets / asset_id / "norm_stats.json").is_file():
            data_factory = dataclasses.replace(
                data_factory,
                assets=dataclasses.replace(assets_cfg, assets_dir=str(ckpt_assets)),
            )
    workers = min(config.num_workers, 2) if num_workers is None else num_workers
    return dataclasses.replace(
        config,
        data=data_factory,
        batch_size=min(num_samples, config.batch_size, 8),
        num_workers=workers,
    )


@torch.no_grad()
def evaluate(
    config,
    checkpoint_dir,
    output_dir,
    *,
    num_samples=32,
    device=None,
    vla_weight_path=None,
    split=None,
    num_workers=None,
):
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vla, tokens, image_only = rlt.load_rlt_pytorch_model(config, checkpoint_dir, device, vla_weight_path)
    eval_config = _resolve_eval_config(
        config, checkpoint_dir, num_samples=num_samples, split=split, num_workers=num_workers
    )
    loader = data_loader.create_data_loader(eval_config, framework="pytorch", shuffle=False)
    rows, features = [], []
    for observation, _ in loader:
        obs = rlt.prepare_observation(observation, device, loader.data_config())
        prefix, mask = vla.extract_prefix_embeddings(obs, train=False, image_only=image_only)
        prefix = prefix.float()
        z = tokens.encode(prefix, mask)
        recon = tokens.decode(z, prefix.shape[1])
        for i in range(min(len(z), num_samples - len(rows))):
            rows.append(reconstruction_metrics(prefix[i], recon[i], mask[i]))
            features.append(z[i].mean(dim=0))
        if len(rows) == num_samples:
            break
    if not rows:
        raise RuntimeError("Evaluation dataloader yielded zero samples")
    results = {"config": config.name, "checkpoint": str(checkpoint_dir), "num_samples": len(rows)}
    for key, values in zip(
        ("mse", "mae", "cosine_sim", "explained_variance"), torch.stack(rows).cpu().numpy().T, strict=True
    ):
        results[f"{key}_mean"] = float(values.mean())
        results[f"{key}_std"] = float(values.std())
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reconstruction_metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    if len(features) >= 3:
        _plot_pca(torch.stack(features).cpu().numpy(), directory)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vla-weight-path")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--device")
    parser.add_argument("--split", choices=("train", "validation"))
    parser.add_argument("--num-workers", type=int)
    args = parser.parse_args()
    args.config = _config.get_config(args.config)
    print(json.dumps(evaluate(**vars(args)), indent=2))
