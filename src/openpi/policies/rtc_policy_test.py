"""Public absolute actions must round-trip through the current observation frame."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi import transforms as t
from openpi.policies import policy_config
from openpi.policies.policy import Policy


class FakeModel:
    config = SimpleNamespace(action_horizon=5, action_dim=4, pytorch_rtc_config=SimpleNamespace(max_delay=3))

    def to(self, device):
        return self

    def eval(self):
        pass

    def sample_actions(self, device, observation, **kwargs):
        self.kwargs = kwargs
        return kwargs.get("prev_actions", torch.zeros((1, 5, 4))).clone()


def make_policy():
    model = FakeModel()
    stats = {"actions": t.NormStats(mean=np.array([1.0, 2.0]), std=np.array([2.0, 3.0]))}
    return model, Policy(
        model,
        is_pytorch=True,
        rtc_action_dim=2,
        transforms=[
            t.DeltaActions([True, False]),
            t.Normalize(stats),
            t.PadStatesAndActions(4),
        ],
        output_transforms=[t.Unnormalize(stats), t.AbsoluteActions([True, False])],
    )


def observation(state=10.0):
    return {
        "state": np.array([state, 0.0]),
        "image": {"base": np.zeros((2, 2, 3), dtype=np.uint8)},
        "image_mask": {"base": np.True_},
    }


def test_absolute_prefix_rebased_and_input_not_mutated():
    model, policy = make_policy()
    previous = np.array([[12.0, 0.3], [13.0, 0.7]], dtype=np.float32)
    original = previous.copy()
    for state in [10.0, 11.0]:
        result = policy.infer({**observation(state), "rtc_prefix_len": 2, "rtc_prev_actions": previous})
        np.testing.assert_allclose(result["actions"][:2, :2], original, atol=1e-6)
        expected = (12 - state - 1) / (2 + 1e-6)
        assert model.kwargs["prev_actions"][0, 0, 0].item() == pytest.approx(expected)
        torch.testing.assert_close(model.kwargs["prefix_len"], torch.tensor([2]))
    np.testing.assert_array_equal(previous, original)


def test_rtc_without_prefix_uses_zero_tensors():
    model, policy = make_policy()
    policy.infer(observation())
    torch.testing.assert_close(model.kwargs["prev_actions"], torch.zeros(1, 5, 4))
    torch.testing.assert_close(model.kwargs["prefix_len"], torch.zeros(1, dtype=torch.long))


def test_disabled_path():
    model, policy = make_policy()
    model.config = SimpleNamespace(pytorch_rtc_config=None)
    policy.infer(observation())
    assert "prev_actions" not in model.kwargs
    assert "prefix_len" not in model.kwargs
    with pytest.raises(ValueError, match="RTC-trained"):
        policy.infer({**observation(), "rtc_prefix_len": 1, "rtc_prev_actions": [[1.0, 2.0]]})


@pytest.mark.parametrize(
    ("length", "actions"),
    [(3, [[1.0, 2.0]] * 3), (2, [[1.0, 2.0]]), (1, [[float("nan"), 0.0]]), (-1, None), (True, [[1.0, 2.0]])],
)
def test_invalid_prefix(length, actions):
    _, policy = make_policy()
    with pytest.raises(ValueError, match=r"RTC|rtc_"):
        policy.infer({**observation(), "rtc_prefix_len": length, "rtc_prev_actions": actions})


@pytest.mark.parametrize("width", [1, 4])
def test_policy_factory_checks_public_action_width_before_padding(tmp_path, width):
    model = FakeModel()
    model.paligemma_with_expert = SimpleNamespace(to_bfloat16_for_selected_params=lambda dtype: None)
    (tmp_path / "model.safetensors").touch()
    data = SimpleNamespace(data_transforms=t.Group(), model_transforms=t.Group(), use_quantile_norm=False)
    config = SimpleNamespace(
        model=SimpleNamespace(load_pytorch=lambda cfg, path: model),
        data=SimpleNamespace(create=lambda dirs, cfg: data),
        assets_dirs=[],
        policy_metadata={},
    )
    stats = {"actions": t.NormStats(mean=np.zeros(2), std=np.ones(2))}
    policy = policy_config.create_trained_policy(config, tmp_path, norm_stats=stats, pytorch_device="cpu")
    with pytest.raises(ValueError, match="expected 2 columns"):
        policy.infer({**observation(), "rtc_prefix_len": 1, "rtc_prev_actions": np.ones((1, width))})


def test_missing_action_width_warns_and_limits_columns(caplog):
    policy = Policy(FakeModel(), is_pytorch=True, transforms=[t.PadStatesAndActions(4)])
    policy.infer({**observation(), "rtc_prefix_len": 1, "rtc_prev_actions": np.ones((1, 2))})
    assert "No rtc_action_dim" in caplog.text
    with pytest.raises(ValueError, match="between 1 and 4"):
        policy.infer({**observation(), "rtc_prefix_len": 1, "rtc_prev_actions": np.ones((1, 5))})


def test_repack_must_forward_actions():
    policy = Policy(FakeModel(), is_pytorch=True, rtc_action_dim=2, transforms=[t.RepackTransform({"state": "state"})])
    with pytest.raises(ValueError, match=r"repack_transforms.*actions"):
        policy.infer({**observation(), "rtc_prefix_len": 1, "rtc_prev_actions": np.ones((1, 2))})
