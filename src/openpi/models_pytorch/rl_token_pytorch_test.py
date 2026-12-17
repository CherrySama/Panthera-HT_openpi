import pytest
import torch

from openpi.models_pytorch.rl_token_pytorch import RLTokenConfig
from openpi.models_pytorch.rl_token_pytorch import RLTokenModelPytorch


@pytest.mark.parametrize("width", [32, 64])
def test_mask_and_gradient_isolation(width):
    torch.manual_seed(4)
    model = RLTokenModelPytorch(RLTokenConfig(2, embed_dim=width, input_dim=64), 20)
    prefix = torch.randn(2, 16, 64, requires_grad=True)
    mask = torch.rand(2, 16) > 0.3
    changed = prefix.detach().masked_fill(~mask[..., None], 1e4)
    tokens = model.encode(prefix, mask)
    assert tokens.shape == (2, 2, width)
    assert model.decode(tokens).shape == (2, 20, 64)
    assert torch.equal(tokens, model.encode(changed, mask))
    loss, info = model(prefix, mask)
    loss.backward()
    assert prefix.grad is None
    grads = [p.grad for p in model.parameters()]
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
    model.zero_grad(set_to_none=True)
    other, other_info = model(changed, mask)
    other.backward()
    torch.testing.assert_close(info, other_info, atol=1e-8, rtol=0)
    torch.testing.assert_close(grads, [p.grad for p in model.parameters()], atol=1e-8, rtol=0)
    mask[1] = False
    with pytest.raises(ValueError, match="at least one valid"):
        model(prefix, mask)
    for bad in [mask.float(), mask[:, :-1]]:
        with pytest.raises(ValueError, match="boolean mask"):
            model.encode(prefix, bad)


def test_overfit():
    torch.manual_seed(0)
    model = RLTokenModelPytorch(RLTokenConfig(embed_dim=64, input_dim=64), 16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    target = torch.randn(2, 16, 64)
    mask = torch.ones(2, 16, dtype=torch.bool)
    initial = model(target, mask)[0].item()
    for _ in range(50):
        optimizer.zero_grad()
        loss, _ = model(target, mask)
        loss.backward()
        optimizer.step()
    assert model(target, mask)[0].item() < initial * 0.1
    unmasked_loss, unmasked_info = model(target)
    torch.testing.assert_close(unmasked_loss, model(target, mask)[0], atol=1e-6, rtol=0)
    assert torch.isfinite(unmasked_info["cosine_sim"])
