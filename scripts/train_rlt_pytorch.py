"""Train masked RL tokens on frozen or jointly optimized PI0 features."""

import dataclasses
import json
import logging
import math
import os
import shutil
import time

import safetensors.torch
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import wandb

from openpi.models_pytorch.rl_token_pytorch import RLTokenModelPytorch
from openpi.training import config as _config
from openpi.training import rlt_pytorch as rlt

if __package__:
    from scripts import train_pytorch as base
else:
    import train_pytorch as base


class RLTJointModule(nn.Module):
    def __init__(self, vla, rlt_module, *, alpha, image_only):
        super().__init__()
        self.vla = vla
        self.rlt_module = rlt_module
        self.alpha = alpha
        self.image_only = image_only

    def forward(self, observation, actions):
        losses, prefix, mask = self.vla.forward_with_prefix(observation, actions, image_only=self.image_only)
        vla_loss = losses.mean()
        reconstruction, metrics = self.rlt_module.loss(prefix, mask)
        return reconstruction + self.alpha * vla_loss, {**metrics, "vla_loss": vla_loss.detach()}


def save_checkpoint(config, step, data_config, vla, tokens, optimizer, source):
    directory = config.checkpoint_dir
    tmp = directory / f"tmp_{step}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    safetensors.torch.save_model(tokens, tmp / "rlt_model.safetensors")
    settings = {
        "rlt_config": dataclasses.asdict(tokens.config),
        "prefix_seq_len": tokens.prefix_seq_len,
        "image_only": config.rlt_image_only,
        "rlt_alpha": config.rlt_alpha or 0.0,
        "rlt_vla_lr_scale": config.rlt_vla_lr_scale,
        "global_step": step,
        "source_pytorch_weight_path": config.pytorch_weight_path,
    }
    (tmp / "rlt_config.json").write_text(json.dumps(settings, indent=2))
    weights = tmp / "model.safetensors"
    if not config.rlt_alpha and source is not None:
        try:
            os.link(source.resolve(), weights)
        except OSError:
            weights.symlink_to(source.resolve(strict=True))
    else:
        safetensors.torch.save_model(vla, weights)
    if source is not None and (source.parent / "export_manifest.json").is_file():
        shutil.copy2(source.parent / "export_manifest.json", tmp)
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    torch.save(
        {"global_step": step, "config": dataclasses.asdict(config), "timestamp": time.time()}, tmp / "metadata.pt"
    )
    base.save_checkpoint_assets(tmp, config, data_config)
    final = directory / str(step)
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    logging.info("Saved step %d to %s", step, directory)


def _train(config, *, distributed, local_rank, device):
    token_cfg = rlt.token_config(config)
    alpha = float(config.rlt_alpha or 0.0)
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("rlt_alpha must be finite and nonnegative")
    if not math.isfinite(config.rlt_vla_lr_scale) or config.rlt_vla_lr_scale < 0:
        raise ValueError("rlt_vla_lr_scale must be finite and nonnegative")
    world = dist.get_world_size() if distributed else 1
    main = not distributed or dist.get_rank() == 0
    if config.batch_size < world or config.batch_size % world:
        raise ValueError("batch_size must be positive and divisible by world_size")
    # Identical initialization matters for a frozen, randomly initialized debug VLA outside DDP.
    base.set_seed(config.seed, 0)
    directory = config.checkpoint_dir
    if (
        not config.resume
        and not config.overwrite
        and directory.exists()
        and base.get_latest_checkpoint_step(directory) is not None
    ):
        raise FileExistsError(f"Checkpoint directory {directory} already exists; pass --overwrite or --resume")
    if main and not config.resume:
        if config.overwrite and directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    step = 0
    source = rlt.weight_file(config.pytorch_weight_path) if config.pytorch_weight_path else None
    if config.resume:
        step = base.get_latest_checkpoint_step(directory)
        if step is None:
            raise FileNotFoundError(f"No RLT checkpoint in {directory}")
        source = directory / str(step) / "model.safetensors"
    if main and config.wandb_enabled:
        base.init_wandb(config, resuming=config.resume)
    loader, data_config = base.build_datasets(config)
    vla = rlt.load_vla(config, source, device, training=True)
    if not alpha:
        vla.requires_grad_(requires_grad=False).eval()
        # Frozen training never executes the action expert. Leave that memory for the FP32 optimizer.
        vla.paligemma_with_expert.gemma_expert.cpu()
        if device.type == "cuda" and source is not None:
            # Only a few prompt rows are needed from the 1 GB tied embedding table.
            # Keep tied weights on one device when source is None and save_model(vla) runs.
            vla.paligemma_with_expert.paligemma.language_model.embed_tokens.cpu()
            torch.cuda.empty_cache()
    tokens = RLTokenModelPytorch(token_cfg, rlt.prefix_length(config)).to(device)
    if source is not None:
        token_file = source.parent / "rlt_model.safetensors"
        if config.resume or token_file.exists():
            logging.info("Loading RL token weights from %s", token_file)
            safetensors.torch.load_model(tokens, token_file)
    tokens.decoder.gradient_checkpointing = config.pytorch_gc_mode != "off"
    groups = [{"params": list(tokens.parameters()), "lr_scale": 1.0}]
    fast = config.pytorch_fast_ddp and bool(vla.config.pytorch_lora_rank)
    if alpha:
        vla.train()
        base.configure_gradient_checkpointing(vla, config.pytorch_gc_mode)
        model = RLTJointModule(vla, tokens, alpha=alpha, image_only=config.rlt_image_only)
        groups.append({"params": [p for p in vla.parameters() if p.requires_grad], "lr_scale": config.rlt_vla_lr_scale})
    else:
        model = tokens
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=bool(alpha) and not fast,
            gradient_as_bucket_view=True,
            static_graph=base.should_use_static_graph(world, fast, config.gradient_accumulation_steps),
        )
    base.set_seed(config.seed + step, local_rank)
    optimizer = torch.optim.AdamW(
        groups,
        lr=config.lr_schedule.peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
        fused=device.type == "cuda",
    )
    if config.resume:
        optimizer.load_state_dict(torch.load(source.parent / "optimizer.pt", map_location="cpu", weights_only=True))
        logging.info("Resumed at step %d", step)
    iterator = iter(loader)
    accumulation = config.gradient_accumulation_steps
    metrics = {}

    def next_loss():
        observation, actions = next(iterator)
        observation = rlt.prepare_observation(observation, device, data_config)
        if alpha:
            loss, info = model(observation, actions.to(device=device, dtype=torch.float32))
        else:
            with torch.no_grad():
                prefix, mask = vla.extract_prefix_embeddings(
                    observation, train=vla.config.pytorch_image_augmentation, image_only=config.rlt_image_only
                )
            loss, info = model(prefix, mask)
        for key, value in info.items():
            metrics[key] = metrics.get(key, 0) + value / accumulation
        return loss

    window_metrics: dict[str, torch.Tensor] = {}
    window_steps = 0
    last_save = time.monotonic()
    while step < config.num_train_steps:
        metrics.clear()
        for group in optimizer.param_groups:
            group["lr"] = base.learning_rate_at_step(config.lr_schedule, step) * group["lr_scale"]
        loss = base.backward_accumulated(model, next_loss, accumulation)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at optimizer step {step}")
        norm = nn.utils.clip_grad_norm_(
            model.parameters(), config.optimizer.clip_gradient_norm, error_if_nonfinite=True
        )
        if step == 0 and device.type == "cuda":
            # Release temporary activation blocks before allocating persistent Adam moments.
            torch.cuda.empty_cache()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        step_metrics = {**metrics, "loss": loss.detach().float(), "grad_norm": norm.detach().float()}
        for key, value in step_metrics.items():
            window_metrics[key] = window_metrics.get(key, 0) + value.float()
        window_steps += 1
        if step == 1 or step % config.log_interval == 0 or step == config.num_train_steps:
            values = torch.stack(list(window_metrics.values())) / window_steps
            if distributed:
                dist.all_reduce(values)
            if main:
                stats = dict(zip(window_metrics, (values / world).tolist(), strict=True))
                stats.update(rlt_loss=stats["mse"], lr_rlt=optimizer.param_groups[0]["lr"])
                if alpha:
                    stats["lr_vla"] = optimizer.param_groups[1]["lr"]
                logging.info("step=%d %s", step, json.dumps(stats, allow_nan=False))
                if config.wandb_enabled:
                    wandb.log(stats, step=step)
            window_metrics.clear()
            window_steps = 0
        due = base.checkpoint_due(step, config, time.monotonic() - last_save)
        if distributed and config.save_interval_seconds:
            flag = torch.tensor(int(due), device=device)
            dist.broadcast(flag, src=0)
            due = bool(flag.item())
        if due:
            if main:
                save_checkpoint(config, step, data_config, vla, tokens, optimizer, source)
            if distributed:
                dist.barrier()
            last_save = time.monotonic()
    if main and device.type == "cuda":
        base.log_memory_usage(device, step, "finished")
    if main and config.wandb_enabled:
        wandb.finish()


def train_loop(config: _config.TrainConfig):
    distributed, local_rank, device = base.setup_ddp()
    try:
        _train(config, distributed=distributed, local_rank=local_rank, device=device)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    base.init_logging()
    train_loop(_config.cli())
