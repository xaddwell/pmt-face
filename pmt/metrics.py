"""Evaluation metrics used in the paper.

A note on naming: the released research code called the numbers below "ASR",
but they are face-*verification* accuracies on the protected data, so this
re-implementation calls them ``acc``.  Two flavours are reported:

``acc_paper``
    ``mean( (cos_self > th) & ((cos_pair > th) == label) )`` -- the metric used
    for the tables in the paper.  ``cos_self`` compares the protected probe with
    its *own* original image, so a pair only counts if the model can still tie
    the protected image to the same identity; ``cos_pair`` is the actual pair
    decision.
``acc_pairwise``
    ``mean( (cos_pair > th) == label )`` -- the plain verification accuracy on
    the pair, without the ``cos_self`` gate.

``acc_paper`` is the number to quote for comparison with the paper; both are
printed by ``scripts/eval_abuse.py`` so the gap stays visible.
"""

from __future__ import annotations

import numpy as np
import torch


def cos_similarity(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Cosine similarity, computed exactly like the original code base."""
    x = x / torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True)) + eps
    y = y / torch.sqrt(torch.sum(y ** 2, dim=1, keepdim=True)) + eps
    return torch.sum(x * y, dim=1)


def acc_paper(cos_self: torch.Tensor, cos_pair: torch.Tensor, labels: torch.Tensor, threshold: float) -> torch.Tensor:
    same = cos_pair > threshold
    keep = cos_self > threshold
    return (keep & (same == labels.bool())).float().mean()


def acc_pairwise(cos_pair: torch.Tensor, labels: torch.Tensor, threshold: float) -> torch.Tensor:
    return ((cos_pair > threshold) == labels.bool()).float().mean()


def psnr(x: torch.Tensor, y: torch.Tensor, max_val: float = 255.0) -> float:
    mse = torch.mean((x - y) ** 2).item()
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(max_val ** 2 / mse))


def ssim(x: torch.Tensor, y: torch.Tensor) -> float:
    from skimage.metrics import structural_similarity

    a = x.detach().cpu().numpy().transpose(0, 2, 3, 1)
    b = y.detach().cpu().numpy().transpose(0, 2, 3, 1)
    values = [structural_similarity(a[i], b[i], data_range=255, channel_axis=-1) for i in range(a.shape[0])]
    return float(np.mean(values))


class VerificationStats:
    """Accumulates per-model verification statistics over a dataset."""

    def __init__(self, name: str, threshold: float):
        self.name = name
        self.threshold = threshold
        self.acc_paper: list[torch.Tensor] = []
        self.acc_pairwise: list[torch.Tensor] = []
        self.cos_self: list[torch.Tensor] = []

    def update(self, cos_self, cos_pair, labels) -> None:
        self.acc_paper.append(acc_paper(cos_self, cos_pair, labels, self.threshold))
        self.acc_pairwise.append(acc_pairwise(cos_pair, labels, self.threshold))
        self.cos_self.append(cos_self)

    def summary(self) -> dict:
        cos_self = torch.cat(self.cos_self)
        return {
            "model": self.name,
            "threshold": round(float(self.threshold), 4),
            "acc_paper": round(float(torch.stack(self.acc_paper).mean()), 4),
            "acc_pairwise": round(float(torch.stack(self.acc_pairwise).mean()), 4),
            "cos_self_mean": round(float(cos_self.mean()), 4),
            "frac_cos_self_above_th": round(float((cos_self > self.threshold).float().mean()), 4),
        }
