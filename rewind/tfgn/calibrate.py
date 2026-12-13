"""Temperature scaling on validation logits and calibration metrics (ECE, NLL, Brier)."""
import numpy as np
import torch
import torch.nn.functional as F


def ece(p, y, bins=15):
    p, y = np.asarray(p), np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def calibration_metrics(z, y, T=1.0):
    z = torch.as_tensor(z, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    p = torch.sigmoid(z / T)
    return {"ece": ece(p.numpy(), y.numpy()), "nll": F.binary_cross_entropy(p, y).item(),
            "brier": ((p - y) ** 2).mean().item()}


def fit_temperature(z, y):
    z = torch.as_tensor(z, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())
