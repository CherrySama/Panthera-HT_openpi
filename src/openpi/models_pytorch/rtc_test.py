import dataclasses
from types import SimpleNamespace

import pytest
import torch
from torch._dynamo.testing import CompileCounter
from transformers.models.gemma import modeling_gemma
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from openpi.models.pi0_config import Pi0Config
from openpi.models.pi0_config import RTCConfig
from openpi.models_pytorch import rtc
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding
from openpi.training.config import get_config


@pytest.mark.parametrize("distribution", ["uniform", "exponential"])
def test_delays_cover_valid_range_and_favor_short_prefixes(distribution):
    torch.manual_seed(4)
    delays = rtc.sample_delays(20000, RTCConfig(max_delay=5, distribution=distribution), "cpu")
    counts = delays.bincount(minlength=5)
    assert delays.min() == 0
    assert delays.max() == 4
    assert (counts > 0).all()
    if distribution == "exponential":
        assert (counts[:-1] > counts[1:]).all()
    else:
        assert counts.max() < counts.min() * 1.2
    # Extreme temperatures must remain numerically stable.
    assert rtc.sample_delays(10, RTCConfig(temperature=1e-30), "cpu").eq(0).all()


def test_clean_prefixes_loss_normalization_and_gradients():
    actions = torch.randn(3, 5, 2)
    noise = torch.randn_like(actions)
    time = torch.tensor([0.2, 0.5, 0.8])
    delays = torch.tensor([0, 2, 4])
    times, mask = rtc.condition_time(time, delays, 5)
    noisy = times[..., None] * noise + (1 - times[..., None]) * actions
    torch.testing.assert_close(noisy[~mask], actions[~mask], rtol=0, atol=0)
    prediction = torch.randn_like(actions, requires_grad=True)
    raw = (prediction - (noise - actions)).square()
    loss = rtc.mask_loss(raw, mask)
    expected = torch.stack([raw[i, delay:].mean() for i, delay in enumerate(delays)])
    torch.testing.assert_close(loss.mean(dim=(1, 2)), expected)
    loss.mean().backward()
    assert prediction.grad[~mask].eq(0).all()
    assert prediction.grad[mask].abs().sum() > 0
    times_zero, mask_zero = rtc.condition_time(time, torch.zeros(3, dtype=torch.long), 5)
    assert torch.equal(times_zero, time[:, None].expand(-1, 5))
    assert torch.equal(rtc.mask_loss(raw, mask_zero), raw)


def test_per_action_time_and_adarms_match_individual_positions():
    device = torch.device("cpu")
    times = torch.tensor([[0.0, 0.3, 0.3], [0.0, 0.0, 0.7]])
    embedded = create_sinusoidal_pos_embedding(times, 8, 0.004, 4.0, device).float()
    norm = GemmaRMSNorm(8, cond_dim=8)
    torch.nn.init.normal_(norm.dense.weight)
    inputs = torch.randn(2, 3, 8, requires_grad=True)
    outputs, gates = norm(inputs, embedded)
    assert outputs.shape == gates.shape == inputs.shape
    for i in range(3):
        cond = create_sinusoidal_pos_embedding(times[:, i], 8, 0.004, 4.0, device).float()
        expected, expected_gate = norm(inputs[:, i : i + 1], cond)
        torch.testing.assert_close(outputs[:, i : i + 1], expected)
        torch.testing.assert_close(gates[:, i : i + 1], expected_gate)
    outputs.square().mean().backward()
    assert torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize(
    "kwargs",
    [{"max_delay": True}, {"max_delay": 0}, {"distribution": "bad"}, {"temperature": 0}, {"temperature": float("nan")}],
)
def test_invalid_rtc_config(kwargs):
    with pytest.raises(ValueError, match="RTC"):
        RTCConfig(**kwargs)


def test_training_config_opt_in_and_jax_rejection():
    original = get_config("pi05_libero")
    enabled = dataclasses.replace(original, model=dataclasses.replace(original.model, pytorch_rtc_config=RTCConfig()))
    assert original.model.pytorch_rtc_config is None
    assert enabled.model.pytorch_rtc_config == RTCConfig()
    assert enabled.model.pytorch_lora_rank == original.model.pytorch_lora_rank
    with pytest.raises(ValueError, match="action_horizon"):
        Pi0Config(action_horizon=4, pytorch_rtc_config=RTCConfig(max_delay=5))
    with pytest.raises(ValueError, match="PyTorch backend"):
        dataclasses.replace(enabled.model, pytorch_lora_rank=0).create(None)

    with pytest.raises(ValueError, match="not a JAX LoRA"):
        dataclasses.replace(original.model, pytorch_lora_rank=8).create(None)


def test_rtc_rejects_stale_gemma_before_model_allocation(monkeypatch):
    def old_forward(self, x, cond):
        return x.unsqueeze(1), cond.unsqueeze(1)

    monkeypatch.setattr(modeling_gemma.GemmaRMSNorm, "forward", old_forward)
    with pytest.raises(ValueError, match=r"RTC.*cp .*modeling_gemma\.py"):
        PI0Pytorch(Pi0Config(pi05=True, pytorch_rtc_config=RTCConfig()))


@pytest.mark.parametrize("prefix", [True, False])
def test_sample_actions_rejects_boolean_prefix(prefix):
    model = SimpleNamespace(config=Pi0Config())
    observation = SimpleNamespace(state=torch.zeros(1, 4))
    with pytest.raises(ValueError, match="prefix_len must be a LongTensor"):
        PI0Pytorch.sample_actions(model, "cpu", observation, prefix_len=prefix)


def test_lock_prefix_compiles_once_for_varying_delays():
    counter = CompileCounter()
    compiled = torch.compile(rtc.lock_prefix, backend=counter, fullgraph=True)
    noise = torch.randn(2, 6, 3)
    previous = torch.randn_like(noise)
    time = torch.tensor(0.75)
    for delay in (0, 2, 5):
        lengths = torch.tensor([delay, 1])
        actions, times = compiled(noise, time, previous, lengths)
        expected_times, mask = rtc.condition_time(time.expand(2), lengths, 6)
        assert torch.equal(times, expected_times)
        assert torch.equal(actions[~mask], previous[~mask])
        assert torch.equal(actions[mask], noise[mask])
    assert counter.frame_count == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_sampler_locks_prefix_at_every_step_and_output(enabled):
    model = PI0Pytorch.__new__(PI0Pytorch)
    torch.nn.Module.__init__(model)
    model.config = Pi0Config(
        action_dim=3, action_horizon=6, pytorch_rtc_config=RTCConfig(max_delay=6) if enabled else None
    )
    obs = SimpleNamespace(state=torch.zeros(2, 3))
    model._preprocess_observation = lambda observation, **kwargs: (None, None, None, None, observation.state)  # noqa: SLF001
    model.embed_prefix = lambda *args: (None, torch.ones(2, 1, dtype=torch.bool), torch.zeros(2, 1))
    model.paligemma_with_expert = SimpleNamespace(forward=lambda **kwargs: (None, None))
    steps = []

    def denoise(state, masks, cache, x_t, time):
        steps.append((x_t.clone(), time.clone()))
        return torch.ones_like(x_t)

    model.denoise_step = denoise
    noise = torch.zeros(2, 6, 3)
    output = model.sample_actions("cpu", obs, noise=noise, num_steps=4)
    assert torch.equal(output, -torch.ones_like(noise))
    assert len(steps) == 4
    for i, (_, time) in enumerate(steps):
        assert torch.equal(time, torch.full((2, 6) if enabled else (2,), 1 - i / 4))
    if enabled:
        steps.clear()
        previous = torch.randn_like(noise)
        lengths = torch.tensor([2, 5])
        output = model.sample_actions("cpu", obs, noise=noise, num_steps=4, prev_actions=previous, prefix_len=lengths)
        for i, (actions, times) in enumerate(steps):
            expected_times, mask = rtc.condition_time(torch.full((2,), 1 - i / 4), lengths, 6)
            assert torch.equal(times, expected_times)
            assert torch.equal(actions[~mask], previous[~mask])
            assert torch.equal(output[~mask], previous[~mask])
            assert torch.equal(output[mask], -torch.ones_like(output[mask]))
