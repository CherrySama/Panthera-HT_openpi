"""Serve RL tokens, raw proprioception and reference action chunks via WebSocket."""

import argparse
import dataclasses
import logging
from pathlib import Path
import threading
import time

import jax
import numpy as np
from openpi_client import base_policy
import torch

from openpi import transforms
from openpi.models.model import Observation
from openpi.models_pytorch.preprocessing_pytorch import IMAGE_KEYS
from openpi.policies import aloha_policy
from openpi.policies import droid_policy
from openpi.policies import libero_policy
from openpi.policies import panthera_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.shared import normalize
from openpi.training import config as _config
from openpi.training.rlt_pytorch import load_rlt_pytorch_model


class RLTInferenceModelPytorch:
    def __init__(self, vla, rlt_module, *, image_only=True, shared_prefix_inference=True, num_steps=10):
        self.vla = vla
        self.rlt_module = rlt_module
        self.device = next(vla.parameters()).device
        self.image_only = image_only
        self.shared_prefix_inference = shared_prefix_inference
        self.num_steps = num_steps
        self._lock = threading.Lock()

    @torch.no_grad()
    def infer(self, observation):
        with self._lock:
            if self.shared_prefix_inference:
                cache = self.vla.prepare_prefix_for_inference(observation)
                if self.image_only:
                    tokens = self.rlt_module.encode(cache.image_prefix_out.float(), cache.image_prefix_mask)
                else:
                    tokens = self.rlt_module.encode(cache.prefix_out.float(), cache.prefix_pad_masks)
                actions = self.vla.sample_actions_from_prefix_cache(cache, num_steps=self.num_steps)
            else:
                prefix, mask = self.vla.extract_prefix_embeddings(
                    observation, train=False, image_only=self.image_only
                )
                tokens = self.rlt_module.encode(prefix.float(), mask)
                actions = self.vla.sample_actions(self.device, observation, num_steps=self.num_steps)
            return actions.cpu().numpy(), tokens.cpu().numpy()


def _camera_views(images):
    aliases = (
        ("base_0_rgb", "global_camera", "top_head", "cam_high", "image"),
        ("left_wrist_0_rgb", "pikaGripperFisheyeCamera", "hand_left", "cam_left_wrist", "wrist_image"),
        ("right_wrist_0_rgb", "pikaGripperDepthCamera", "hand_right", "cam_right_wrist", "right_wrist_image"),
    )
    return [next((images[k] for k in keys if k in images), None) for keys in aliases]


def _observation_repack(group):
    # Dataset repacks also specify training targets, which are absent at inference.
    return [
        dataclasses.replace(t, structure={k: v for k, v in t.structure.items() if k != "actions"})
        if isinstance(t, transforms.RepackTransform)
        else t
        for t in group.inputs
    ]


class RLTPolicyPytorch(base_policy.BasePolicy):
    def __init__(
        self,
        model,
        config,
        checkpoint_dir,
        *,
        default_prompt=None,
        apply_repack=False,
        pad_batch=False,
        proprio_dim=None,
        action_dim=None,
        chunk_len=None,
    ):
        self.model = model
        self.config = config
        self.pad_batch = pad_batch
        data = config.data.create(config.assets_dirs, config.model)
        self.fake = data.repo_id == "fake"
        self.adapter = next(iter(data.data_transforms.inputs), None)
        stats = data.norm_stats
        if data.asset_id:
            for root in (Path(checkpoint_dir) / "assets", config.assets_dirs):
                if (root / data.asset_id / "norm_stats.json").is_file():
                    stats = normalize.load(root / data.asset_id)
                    break
            if stats is None:
                raise FileNotFoundError(f"Missing norm_stats.json for {data.asset_id}")
        self._repack = _observation_repack(data.repack_transforms) if apply_repack else []
        self._prompt = transforms.InjectDefaultPrompt(default_prompt)
        self._input_transform = transforms.compose(
            [
                *data.data_transforms.inputs,
                transforms.Normalize(stats, use_quantiles=data.use_quantile_norm),
                *data.model_transforms.inputs,
            ]
        )
        self._output_transform = transforms.compose(
            [
                *data.model_transforms.outputs,
                transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
                *data.data_transforms.outputs,
                *(data.repack_transforms.outputs if apply_repack else ()),
            ]
        )
        # Infer the physical action width after unpadding, delta conversion and robot transforms.
        cfg = config.model
        example = self._output_transform(
            {
                "state": np.zeros(cfg.action_dim, dtype=np.float32),
                "actions": np.zeros((cfg.action_horizon, cfg.action_dim), dtype=np.float32),
            }
        )["actions"]
        self.physical_dim = example.shape[-1]
        self.action_dim = action_dim or example.shape[-1]
        self.proprio_dim = proprio_dim or self.action_dim
        self.chunk_len = chunk_len or cfg.action_horizon
        if (
            not 0 < self.action_dim <= example.shape[-1]
            or not 0 < self.chunk_len <= example.shape[0]
            or self.proprio_dim < 1
        ):
            raise ValueError("Invalid action_dim, chunk_len or proprio_dim")
        self.metadata = {
            **(config.policy_metadata or {}),
            "has_rl_token": True,
            "z_dim": model.rlt_module.config.z_dim,
            "proprio_dim": self.proprio_dim,
            "chunk_len": self.chunk_len,
            "action_dim": self.action_dim,
            "supports_batch": True,
            "shared_prefix_inference": model.shared_prefix_inference,
            "backend": "pytorch",
        }

    def _prepare(self, obs):
        item = dict(obs)
        prompt = item.get("prompt")
        for transform in self._repack:
            item = transform(item)
        if prompt is not None and "prompt" not in item:
            item["prompt"] = prompt
        item = self._prompt(item)
        images = item.get("images", item.get("image"))
        if isinstance(images, dict) and isinstance(
            self.adapter, (libero_policy.LiberoInputs, panthera_policy.PantheraInputs)
        ):
            base, left, right = _camera_views(images)
            if base is not None:
                item["image"] = base
            if left is not None:
                item["wrist_image"] = left
                item["left_wrist_image"] = left
            if right is not None:
                item["right_wrist_image"] = right
        if isinstance(self.adapter, libero_policy.LiberoInputs):
            for key in ("image", "wrist_image", "state"):
                target_key = f"observation/{key}"
                if target_key not in item and key in item:
                    item[target_key] = item[key]
        state = item.get("state", item.get("observation/state"))
        if state is None and isinstance(self.adapter, droid_policy.DroidInputs):
            state = np.r_[item["observation/joint_position"], item["observation/gripper_position"]]
        if state is None:
            raise KeyError("Observation is missing required 'state' or 'observation/state'")
        raw = np.asarray(state, dtype=np.float32).reshape(-1).copy()
        if raw.size == 0 or not np.isfinite(raw).all():
            raise ValueError("Observation state must be non-empty and finite")
        if self.fake:
            views = _camera_views(images) if isinstance(images, dict) else [images, item.get("wrist_image"), None]
            cfg = self.config.model
            item = {
                "state": transforms.pad_to_dim(raw, cfg.action_dim),
                "image": {
                    k: v if v is not None else np.zeros_like(views[0]) for k, v in zip(IMAGE_KEYS, views, strict=True)
                },
                "image_mask": item.get(
                    "image_mask", {k: v is not None for k, v in zip(IMAGE_KEYS, views, strict=True)}
                ),
                "tokenized_prompt": item.get("tokenized_prompt", np.zeros(cfg.max_token_len, dtype=np.int32)),
                "tokenized_prompt_mask": item.get("tokenized_prompt_mask", np.ones(cfg.max_token_len, dtype=bool)),
            }
        return raw, self._input_transform(item)

    def infer(self, obs):
        batch = "batch" in obs
        items = obs["batch"] if batch else [obs]
        n = len(items)
        if n == 0:
            return {"batch_results": []}
        raw, inputs = zip(*(self._prepare(item) for item in items), strict=True)
        size = next((k for k in (1, 2, 4, 6, 8, 10, 12, 16) if k >= n), n) if self.pad_batch else n
        padded = [*inputs, *([inputs[-1]] * (size - n))]
        tensors = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device=self.model.device), *padded)
        observation = Observation.from_dict(tensors)
        start = time.perf_counter()
        actions, tokens = self.model.infer(observation)
        elapsed = (time.perf_counter() - start) * 1000
        results = []
        for i in range(n):
            output = self._output_transform({"state": inputs[i]["state"], "actions": actions[i]})
            physical = np.asarray(output["actions"], dtype=np.float32)
            proprio = transforms.pad_to_dim(raw[i][: self.proprio_dim], self.proprio_dim)
            z_rl = tokens[i].reshape(-1).astype(np.float32)
            ref_chunk = physical[: self.chunk_len, : self.action_dim].copy()
            if not (np.isfinite(z_rl).all() and np.isfinite(proprio).all() and np.isfinite(ref_chunk).all()):
                raise FloatingPointError("RLT inference produced nonfinite outputs")
            results.append(
                {
                    "z_rl": z_rl,
                    "proprio": proprio,
                    "ref_chunk": ref_chunk,
                    "policy_timing": {"infer_ms": elapsed / n},
                    "_raw_actions": physical,
                    "_raw_rl_token": tokens[i].astype(np.float32),
                }
            )
        if not batch:
            return results[0]
        return {
            "batch_results": results,
            "batch_size": n,
            "padded_size": size,
            "total_infer_ms": elapsed,
            "per_sample_infer_ms": elapsed / n,
        }

    def warmup(self):
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        state = np.zeros(self.config.model.action_dim if self.fake else self.physical_dim, dtype=np.float32)
        if isinstance(self.adapter, libero_policy.LiberoInputs) and self._repack:
            item = {"observation/image": image, "observation/wrist_image": image, "observation/state": state}
        elif isinstance(self.adapter, aloha_policy.AlohaInputs):
            item = aloha_policy.make_aloha_example()
        elif isinstance(self.adapter, droid_policy.DroidInputs):
            item = droid_policy.make_droid_example()
        elif isinstance(self.adapter, (libero_policy.LiberoInputs, panthera_policy.PantheraInputs)):
            item = {
                "image": image,
                "wrist_image": image,
                "state": state,
                "left_wrist_image": image,
                "right_wrist_image": image,
            }
        else:
            item = {"images": dict.fromkeys(IMAGE_KEYS, image), "state": state}
        item["prompt"] = "warmup"
        for transform in reversed(self._repack):
            if isinstance(transform, transforms.RepackTransform):
                flat = transforms.flatten_dict(item)
                repacked = transforms.unflatten_dict(
                    {
                        src: flat[key]
                        for key, src in transforms.flatten_dict(transform.structure).items()
                        if key in flat
                    }
                )
                if "prompt" in item and "prompt" not in repacked:
                    repacked["prompt"] = item["prompt"]
                item = repacked
        self.infer(item)
        self.infer({"batch": [item, item]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--vla-weight-path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shared-prefix-inference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--apply-repack", action="store_true")
    parser.add_argument("--pad-batch", action="store_true")
    parser.add_argument("--default-prompt")
    parser.add_argument("--action-dim", type=int)
    parser.add_argument("--proprio-dim", type=int)
    parser.add_argument("--chunk-len", type=int)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)
    config = _config.get_config(args.config)
    vla, tokens, image_only = load_rlt_pytorch_model(config, args.checkpoint_dir, args.device, args.vla_weight_path)
    model = RLTInferenceModelPytorch(
        vla,
        tokens,
        image_only=image_only,
        shared_prefix_inference=args.shared_prefix_inference,
        num_steps=args.num_steps,
    )
    policy = RLTPolicyPytorch(
        model,
        config,
        args.checkpoint_dir,
        default_prompt=args.default_prompt,
        apply_repack=args.apply_repack,
        pad_batch=args.pad_batch,
        action_dim=args.action_dim,
        proprio_dim=args.proprio_dim,
        chunk_len=args.chunk_len,
    )
    policy.warmup()
    logging.info("Serving on %s:%d with metadata %s", args.host, args.port, policy.metadata)
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
