import numpy as np
import torch
import pytest
from rewind.tfgn.data import load_assets
from rewind.tfgn.model import HP, count_parameters
from rewind.tfgn.variants import build_model, ARCHS
from rewind.tfgn.losses import focal_bce_loss


def toy_batch(B=3, T=40, N=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(B, T, N, 28, generator=g)
    X[..., 27] = torch.randint(1, 172, (B, 1, N), generator=g).float().expand(B, T, N)
    team = torch.tensor([[100, 100, 200, 200, 0]] * B)
    node_mask = torch.tensor([[True, True, True, True, False]] * B)
    time_mask = torch.zeros(B, T, dtype=torch.bool)
    for i, L in enumerate((T, T - 5, 3)):
        time_mask[i, :L] = True
    X[:, :, 4] = 0
    y = torch.zeros(B, N)
    y[:, 1] = 1
    return X, time_mask, node_mask, team, y


@pytest.mark.parametrize("arch", ARCHS)
def test_forward_shapes_and_padding_invariance(arch):
    table, vocab = load_assets()
    assert table.shape == (173, 24) and len(vocab) == 172
    torch.manual_seed(0)
    model = build_model(arch, table, np.zeros(27, np.float32), np.ones(27, np.float32), HP).eval()
    X, tm, nm, team, y = toy_batch()
    with torch.no_grad():
        z = model(X, tm, nm, team)
        X2 = X.clone()
        X2[:, :, 4, :27] = torch.rand_like(X2[:, :, 4, :27]) * 5 + 1
        z2 = model(X2, tm, nm, team)
        X3 = X.clone()
        X3[1, 35:, :, :27] = 7.0
        z3 = model(X3, tm, nm, team)
    assert z.shape == (3, 5) and torch.isfinite(z).all()
    assert torch.allclose(z[nm], z2[nm], atol=1e-5)
    assert torch.allclose(z[nm], z3[nm], atol=1e-5)
    model.train()
    loss = focal_bce_loss(model(X, tm, nm, team)[nm], y[nm])
    loss.backward()
    assert torch.isfinite(model.head.weight.grad).all()
    if arch == "tfgn":
        assert count_parameters(model) > 100000
    if arch in ("gcn", "settrans"):
        assert model.proj_pp.weight.grad is None
    if arch == "notemp":
        assert not hasattr(model, "tenc")
