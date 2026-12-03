"""Alpha-balanced focal binary cross-entropy, the only training loss of TFGN and its variants."""
import torch
import torch.nn.functional as F


def focal_bce_loss(logits, targets, gamma=2.5, alpha=0.6, reduction="mean"):
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1 - pt).clamp(min=1e-6) ** gamma * ce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss
