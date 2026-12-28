import pytest
import safetensors.torch
import torch
from torch import nn

from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
from openpi.models_pytorch.lora import LoRALinear
from openpi.models_pytorch.lora import configure_lora
from openpi.models_pytorch.lora import load_training_weights


def test_zero_initialized_adapter_preserves_base_and_updates_both_factors():
    torch.manual_seed(42)
    base = nn.Linear(8, 4)
    inputs = torch.randn(3, 8)
    expected = base(inputs).detach()
    frozen_weight = base.weight.detach().clone()
    frozen_bias = base.bias.detach().clone()
    base.requires_grad_(requires_grad=False)
    model = LoRALinear(base, rank=2, alpha=4)
    assert torch.equal(model(inputs), expected)
    before_a = model.lora_A.detach().clone()
    optimizer = torch.optim.AdamW([model.lora_A, model.lora_B], lr=0.01, weight_decay=0)
    for step in range(2):
        optimizer.zero_grad()
        model(inputs).square().mean().backward()
        assert model.lora_B.grad.abs().sum() > 0
        if step == 0:
            assert model.lora_A.grad.abs().sum() == 0
        else:
            assert model.lora_A.grad.abs().sum() > 0
        optimizer.step()
    assert not torch.equal(model.lora_A, before_a)
    assert model.lora_B.abs().sum() > 0
    assert base.weight.grad is None
    assert base.bias.grad is None
    assert torch.equal(base.weight, frozen_weight)
    assert torch.equal(base.bias, frozen_bias)


def test_base_and_full_adapter_checkpoints_load_but_incompatible_ones_fail(tmp_path):
    base = nn.Linear(8, 4)
    base_path = str(tmp_path / "base.safetensors")
    safetensors.torch.save_model(base, base_path)
    base.requires_grad_(requires_grad=False)
    model = LoRALinear(base, rank=2, alpha=4)
    load_training_weights(model, base_path)
    with torch.no_grad():
        model.lora_B.fill_(0.1)
    full_path = str(tmp_path / "full.safetensors")
    safetensors.torch.save_model(model, full_path)
    restored = LoRALinear(nn.Linear(8, 4), rank=2, alpha=4)
    load_training_weights(restored, full_path)
    inputs = torch.randn(3, 8)
    assert torch.equal(model(inputs), restored(inputs))

    state = dict(model.state_dict())
    del state["lora_A"]
    bad_path = str(tmp_path / "bad.safetensors")
    safetensors.torch.save_file(state, bad_path)
    with pytest.raises(RuntimeError, match="partial_adapters=True"):
        load_training_weights(restored, bad_path)
    del state["weight"]
    safetensors.torch.save_file(state, bad_path)
    with pytest.raises(RuntimeError, match=r"missing_base=.*weight"):
        load_training_weights(restored, bad_path)


def test_bfloat16_inference_preserves_loaded_adapter_values():
    model = PaliGemmaWithExpertModel.__new__(PaliGemmaWithExpertModel)
    nn.Module.__init__(model)
    model.proj = LoRALinear(nn.Linear(8, 4), rank=2, alpha=4)
    nn.init.constant_(model.proj.lora_B, 0.123456)
    a, b = model.proj.lora_A.detach().clone(), model.proj.lora_B.detach().clone()
    model.to_bfloat16_for_selected_params("bfloat16")
    assert model.proj.weight.dtype == torch.bfloat16
    assert model.proj.lora_A.dtype == model.proj.lora_B.dtype == torch.float32
    torch.testing.assert_close(model.proj.lora_A, a, rtol=0, atol=0)
    torch.testing.assert_close(model.proj.lora_B, b, rtol=0, atol=0)


@pytest.mark.parametrize("train_heads", [False, True])
def test_configure_lora_optional_heads(train_heads):
    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.language_model = nn.Module()
    model.backbone.language_model.layers = nn.ModuleList([nn.ModuleDict({"k_proj": nn.Linear(4, 4)})])
    model.vision_tower = nn.Linear(4, 4)
    heads = (
        "action_in_proj",
        "action_out_proj",
        "state_proj",
        "time_mlp_in",
        "time_mlp_out",
        "action_time_mlp_in",
        "action_time_mlp_out",
    )
    for name in heads:
        setattr(model, name, nn.Linear(4, 4))
    configure_lora(model, rank=2, alpha=4, train_heads=train_heads)
    for name, param in model.named_parameters():
        assert param.requires_grad == (
            name.endswith(("lora_A", "lora_B")) or (train_heads and name.split(".")[0] in heads)
        )
