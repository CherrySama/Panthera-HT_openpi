"""Check accumulation against a real large-batch update, including DDP unused parameters."""

import dataclasses
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from openpi.models_pytorch import gemma_pytorch
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import preprocessing_pytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training.config import get_config
from openpi.training.data_loader import TorchDataLoader
from openpi.training.optimizer import SGD
from openpi.training.optimizer import CosineDecaySchedule
from openpi.training.optimizer import RsqrtDecaySchedule
from openpi.training.optimizer import WarmupStableDecaySchedule

spec = importlib.util.spec_from_file_location("train_accum_target", Path(__file__).with_name("train_pytorch.py"))
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


def test_wsd_phases_and_reference_schedule():
    schedule = WarmupStableDecaySchedule()
    expected = {0: 5e-5 / 1001, 1000: 5e-5, 30000: 5e-5, 40000: 5e-5, 45000: 1.25e-5, 50000: 0, 60000: 0}
    for step, lr in expected.items():
        assert trainer.learning_rate_at_step(schedule, step) == pytest.approx(lr)
        assert float(schedule.create()(step)) == pytest.approx(lr, abs=1e-10)
    cosine = CosineDecaySchedule(warmup_steps=500, peak_lr=5e-5, decay_steps=20000, decay_lr=5e-6)
    for step in [0, 50, 499, 500, 15000, 20000, 25000]:
        assert trainer.learning_rate_at_step(cosine, step) == pytest.approx(float(cosine.create()(step)), abs=1e-10)


def _model():
    torch.manual_seed(17)
    model = torch.nn.Linear(3, 2).double()
    model.register_parameter("unused", torch.nn.Parameter(torch.ones(1, dtype=torch.float64)))
    return model


def _batch():
    gen = torch.Generator().manual_seed(21)
    return torch.randn(16, 3, generator=gen).double(), torch.randn(16, 2, generator=gen).double()


def _check_update(model, inputs, targets):
    reference = _model()
    x, y = _batch()
    reference_loss = (reference(x) - y).square().mean()
    reference_loss.backward()
    iterator = iter(zip(inputs.chunk(4), targets.chunk(4), strict=True))

    def loss_fn():
        a, b = next(iterator)
        return (model(a) - b).square().mean()

    loss = trainer.backward_accumulated(model, loss_fn, 4)
    if dist.is_initialized():
        dist.all_reduce(loss)
        loss /= dist.get_world_size()
    torch.testing.assert_close(loss, reference_loss)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        if q.grad is None:
            assert p.grad is None
        else:
            torch.testing.assert_close(p.grad, q.grad)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.3)
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.3)
    torch.optim.AdamW(model.parameters(), lr=5e-5).step()
    torch.optim.AdamW(reference.parameters(), lr=5e-5).step()
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_single_device_accumulation():
    _check_update(_model(), *_batch())


def _ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = torch.nn.parallel.DistributedDataParallel(
            _model(),
            find_unused_parameters=trainer.should_find_unused_parameters(
                fast_ddp=True, use_static_graph=False, lora_rank=0
            ),
        )
        x, y = _batch()
        _check_update(model, x.chunk(2)[rank], y.chunk(2)[rank])
    finally:
        dist.destroy_process_group()


def test_ddp_accumulation_matches_global_batch(tmp_path):
    mp.spawn(_ddp_worker, args=("file://" + str(tmp_path / "rendezvous"),), nprocs=2, join=True)


def test_disabled_augmentation(monkeypatch):
    cfg = dataclasses.replace(get_config("pi05_libero").model, pytorch_image_augmentation=False)
    flags = []
    observation = SimpleNamespace(
        images={}, image_masks={}, tokenized_prompt=None, tokenized_prompt_mask=None, state=None
    )

    def preprocess(obs, *, train, image_keys):
        assert image_keys == cfg.image_keys
        flags.append(train)
        return obs

    monkeypatch.setattr(preprocessing_pytorch, "preprocess_observation_pytorch", preprocess)
    pi0_pytorch.PI0Pytorch._preprocess_observation(SimpleNamespace(config=cfg), observation, train=True)  # noqa: SLF001
    assert flags == [False]


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_accumulation(value):
    cfg = get_config("pi05_libero")
    with pytest.raises(ValueError, match="positive integer"):
        dataclasses.replace(cfg, gradient_accumulation_steps=value)


def test_distributed_sampler_advances_epoch():

    dataset = [np.array([i]) for i in range(12)]
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=2, rank=0, seed=11)
    loader = TorchDataLoader(dataset, local_batch_size=2, sampler=sampler, num_batches=6, framework="pytorch")
    batches = list(loader)
    first = torch.cat(batches[:3]).flatten().tolist()
    second = torch.cat(batches[3:]).flatten().tolist()
    sampler.set_epoch(0)
    assert first == list(sampler)
    sampler.set_epoch(1)
    assert second == list(sampler)
    assert first != second


class _FakeNorm(torch.nn.Module):
    def forward(self, x, cond=None):
        return x, None


class _FakeMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = torch.nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return x


class _FakeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _FakeMLP()
        self.input_layernorm = _FakeNorm()
        self.post_attention_layernorm = _FakeNorm()
        self.self_attn = SimpleNamespace(
            q_proj=torch.nn.Linear(8, 8, bias=False),
            k_proj=torch.nn.Linear(8, 8, bias=False),
            v_proj=torch.nn.Linear(8, 8, bias=False),
            o_proj=torch.nn.Linear(8, 8, bias=False),
            head_dim=1,
            scaling=1.0,
        )


def _fake_pi0_model():

    model = SimpleNamespace(
        gradient_checkpointing_enabled=False,
        paligemma_with_expert=SimpleNamespace(
            paligemma=SimpleNamespace(
                language_model=SimpleNamespace(gradient_checkpointing=False),
                vision_tower=SimpleNamespace(gradient_checkpointing=False),
            ),
            gemma_expert=SimpleNamespace(model=SimpleNamespace(gradient_checkpointing=False)),
        ),
    )
    model.gradient_checkpointing_enable = lambda: PI0Pytorch.gradient_checkpointing_enable(model)
    model.gradient_checkpointing_disable = lambda: PI0Pytorch.gradient_checkpointing_disable(model)
    return model


def test_configure_gradient_checkpointing_modes():
    m = _fake_pi0_model()

    assert trainer.configure_gradient_checkpointing(m, "default") is True
    assert m.gradient_checkpointing_enabled is True
    assert m.paligemma_with_expert.gradient_checkpointing_disabled is False
    assert m.paligemma_with_expert.gradient_checkpointing_stride == 1
    assert m.paligemma_with_expert.gemma_expert.model.gradient_checkpointing is True

    assert trainer.configure_gradient_checkpointing(m, "single_layer") is True
    assert m.gradient_checkpointing_enabled is False
    assert m.paligemma_with_expert.gradient_checkpointing_disabled is False
    assert m.paligemma_with_expert.gradient_checkpointing_stride == 1
    assert m.paligemma_with_expert.gemma_expert.model.gradient_checkpointing is True

    assert trainer.configure_gradient_checkpointing(m, "half_layers") is True
    assert m.gradient_checkpointing_enabled is False
    assert m.paligemma_with_expert.gradient_checkpointing_disabled is False
    assert m.paligemma_with_expert.gradient_checkpointing_stride == 2
    assert m.paligemma_with_expert.gemma_expert.model.gradient_checkpointing is True

    assert trainer.configure_gradient_checkpointing(m, "off") is False
    assert m.gradient_checkpointing_enabled is False
    assert m.paligemma_with_expert.gradient_checkpointing_disabled is True
    assert m.paligemma_with_expert.paligemma.language_model.gradient_checkpointing is False
    assert m.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing is False
    assert m.paligemma_with_expert.gemma_expert.model.gradient_checkpointing is False

    # Re-enabling after off clears the explicit disabled flag.
    assert trainer.configure_gradient_checkpointing(m, "default") is True
    assert m.paligemma_with_expert.gradient_checkpointing_disabled is False

    with pytest.raises(ValueError, match="Unsupported pytorch_gc_mode"):
        trainer.configure_gradient_checkpointing(m, "invalid")


def test_gemma_forward_respects_gc_disabled_and_stride(monkeypatch):

    calls = []

    def spy_checkpoint(fn, *args, **kwargs):
        calls.append(getattr(fn, "__name__", str(fn)))
        return fn(*args)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", spy_checkpoint)
    monkeypatch.setattr(
        gemma_pytorch.modeling_gemma,
        "apply_rotary_pos_emb",
        lambda q, k, cos, sin, unsqueeze_dim=1: (q, k),
    )
    monkeypatch.setattr(
        gemma_pytorch.modeling_gemma,
        "eager_attention_forward",
        lambda attn, q, k, v, attention_mask, scaling: (q.transpose(1, 2).contiguous(), None),
    )

    def make_pwe():
        text_cfg = SimpleNamespace(num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=8)
        lang_layers = torch.nn.ModuleList([_FakeLayer() for _ in range(4)])
        exp_layers = torch.nn.ModuleList([_FakeLayer() for _ in range(4)])

        def rotary(dummy, pos):
            return torch.ones_like(dummy), torch.zeros_like(dummy)

        pwe = gemma_pytorch.PaliGemmaWithExpertModel.__new__(gemma_pytorch.PaliGemmaWithExpertModel)
        torch.nn.Module.__init__(pwe)
        pwe.paligemma = SimpleNamespace(
            config=SimpleNamespace(text_config=text_cfg),
            model=SimpleNamespace(language_model=SimpleNamespace(rotary_emb=rotary)),
            language_model=SimpleNamespace(
                layers=lang_layers,
                norm=_FakeNorm(),
                config=SimpleNamespace(head_dim=1),
                gradient_checkpointing=False,
            ),
        )
        pwe.gemma_expert = SimpleNamespace(
            model=SimpleNamespace(
                layers=exp_layers,
                norm=_FakeNorm(),
                config=SimpleNamespace(head_dim=1),
                gradient_checkpointing=False,
            ),
        )
        pwe.train()
        return pwe

    pwe = make_pwe()
    inp = [torch.randn(1, 2, 8), torch.randn(1, 2, 8)]
    mask = torch.zeros(1, 1, 4, 4)
    pos = torch.arange(4).unsqueeze(0)

    # Mode "off": explicit disabled flag prevents forced GC and skips all checkpoint calls.
    pwe.gradient_checkpointing_disabled = True
    calls.clear()
    pwe.forward(attention_mask=mask, position_ids=pos, inputs_embeds=inp, use_cache=False, adarms_cond=[None, None])
    assert calls == []
    assert pwe.gemma_expert.model.gradient_checkpointing is False

    # Mode "half_layers": stride=2 checkpoints layers 0 and 2 plus final norm.
    pwe.gradient_checkpointing_disabled = False
    pwe.gradient_checkpointing_stride = 2
    pwe.gemma_expert.model.gradient_checkpointing = True
    calls.clear()
    pwe.forward(attention_mask=mask, position_ids=pos, inputs_embeds=inp, use_cache=False, adarms_cond=[None, None])
    assert calls.count("compute_layer_complete") == 2
    assert calls.count("compute_final_norms") == 1

    # Mode "default"/"single_layer": stride=1 checkpoints all 4 layers plus final norm.
    pwe.gradient_checkpointing_stride = 1
    calls.clear()
    pwe.forward(attention_mask=mask, position_ids=pos, inputs_embeds=inp, use_cache=False, adarms_cond=[None, None])
    assert calls.count("compute_layer_complete") == 4
    assert calls.count("compute_final_norms") == 1


def test_training_defaults_and_static_graph_guard():
    cfg = get_config("pi05_libero")
    assert cfg.pytorch_gc_mode == "default"
    assert cfg.pytorch_fast_ddp is False
    fast_half = dataclasses.replace(cfg, pytorch_gc_mode="half_layers", pytorch_fast_ddp=True)
    assert fast_half.pytorch_gc_mode == "half_layers"
    assert fast_half.pytorch_fast_ddp is True
    assert dataclasses.replace(cfg, pytorch_gc_mode="off").pytorch_gc_mode == "off"
    with pytest.raises(ValueError, match="Unsupported pytorch_gc_mode"):
        dataclasses.replace(cfg, pytorch_gc_mode="bogus")

    assert trainer.should_use_static_graph(world_size=4, fast_ddp=True, gradient_accumulation_steps=1) is True
    assert trainer.should_use_static_graph(world_size=4, fast_ddp=True, gradient_accumulation_steps=2) is False
    assert trainer.should_use_static_graph(world_size=8, fast_ddp=False, gradient_accumulation_steps=1) is True
    assert trainer.should_use_static_graph(world_size=8, fast_ddp=False, gradient_accumulation_steps=8) is False


@pytest.mark.parametrize(
    ("fast", "static", "rank", "expected"),
    [
        (False, False, 0, True),
        (False, True, 0, True),
        (False, False, 16, True),
        (False, True, 16, True),
        (True, False, 0, True),
        (True, True, 0, False),
        (True, False, 16, False),
        (True, True, 16, False),
    ],
)
def test_find_unused_parameters(fast, static, rank, expected):
    assert trainer.should_find_unused_parameters(fast, static, rank) is expected


def test_rsqrt_and_custom_schedule_match_reference():
    schedule = RsqrtDecaySchedule(warmup_steps=10, peak_lr=5e-5, timescale=100)
    reference = schedule.create()
    for step in (0, 1, 9, 10, 11, 110, 1000):
        assert trainer.learning_rate_at_step(schedule, step) == pytest.approx(float(reference(step)))
    custom = SimpleNamespace(create=lambda: lambda step: np.float32(step / 100))
    assert trainer.learning_rate_at_step(custom, 5) == pytest.approx(0.05)


def test_unsupported_optimizer_rejected_before_setup():
    config = dataclasses.replace(get_config("pi05_libero"), optimizer=SGD())
    with pytest.raises(NotImplementedError, match=r"AdamW.*SGD"):
        trainer.validate_training_config(config)


def test_log_completed_steps_and_partial_interval():
    config = SimpleNamespace(log_interval=100, num_train_steps=203)
    assert [step for step in range(204) if trainer.log_due(step, config)] == [100, 200, 203]
    infos = [{"loss": n, "learning_rate": 0.1, "grad_norm": 1.0} for n in (1, 2, 3)]
    metrics = trainer.training_metrics(infos, elapsed=6.0)
    assert metrics["loss"] == 2.0
    assert metrics["time_per_step"] == 2.0
