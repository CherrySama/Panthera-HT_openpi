from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        rtc_action_dim: int | None = None,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            rtc_action_dim: Public action width before normalization and padding.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._rtc_action_dim = rtc_action_dim

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        # RTC requests carry absolute, already time-aligned actions in the same
        # coordinates as the public policy output. Rebase against THIS observation.
        prefix_len = inputs.pop("rtc_prefix_len", 0)
        previous = inputs.pop("rtc_prev_actions", None)
        if isinstance(prefix_len, bool) or not isinstance(prefix_len, (int, np.integer)):
            raise ValueError("rtc_prefix_len must be an integer")
        prefix_len = int(prefix_len)
        if prefix_len < 0 or (prefix_len == 0 and previous is not None):
            raise ValueError("RTC actions require a positive rtc_prefix_len")
        config = getattr(self._model, "config", None)
        rtc_config = getattr(config, "pytorch_rtc_config", None) if self._is_pytorch_model else None
        if prefix_len:
            if rtc_config is None:
                raise ValueError("RTC prefix requires a PyTorch RTC-trained model")
            if prefix_len >= rtc_config.max_delay or prefix_len > config.action_horizon:
                raise ValueError("RTC prefix exceeds the trained delay range")
            previous = np.asarray(previous, dtype=np.float32)
            if (
                previous.ndim != 2
                or previous.shape[0] < prefix_len
                or previous.shape[0] > config.action_horizon
                or not np.isfinite(previous).all()
            ):
                raise ValueError("rtc_prev_actions must contain finite aligned [steps, action_dim] actions")
            if self._rtc_action_dim is None:
                logging.warning("No rtc_action_dim available. Only checking rtc_prev_actions against model action_dim.")
                if not 0 < previous.shape[1] <= config.action_dim:
                    raise ValueError(f"rtc_prev_actions width must be between 1 and {config.action_dim}")
            elif previous.shape[1] != self._rtc_action_dim:
                raise ValueError(f"rtc_prev_actions expected {self._rtc_action_dim} columns, got {previous.shape[1]}")
            # Pad only unused positions; the sampler locks exactly prefix_len steps.
            inputs["actions"] = np.concatenate(
                [
                    previous.copy(),
                    np.repeat(previous[-1:], config.action_horizon - len(previous), axis=0),
                ]
            )
        inputs = self._input_transform(inputs)
        if rtc_config is not None:
            action_shape = (config.action_horizon, config.action_dim)
            if prefix_len:
                if "actions" not in inputs:
                    raise ValueError('RTC input transforms dropped "actions". repack_transforms must pass "actions" through.')
                rtc_actions = inputs.pop("actions")
                if np.shape(rtc_actions) != action_shape or not np.isfinite(rtc_actions).all():
                    raise ValueError("RTC input transforms must produce finite model-space actions")
            else:
                rtc_actions = np.zeros(action_shape, dtype=np.float32)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if rtc_config is not None:
            sample_kwargs.update(
                prev_actions=torch.as_tensor(rtc_actions, device=self._pytorch_device, dtype=torch.float32)[None],
                prefix_len=torch.tensor([prefix_len], dtype=torch.long),
            )
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
