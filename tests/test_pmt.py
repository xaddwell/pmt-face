"""Unit tests for the transformation itself (no dataset, no checkpoints needed).

    python -m pytest tests -q          # or: python tests/test_pmt.py
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pmt import PMT, build_kernel, cos_similarity  # noqa: E402


class ToyEncoder(nn.Module):
    """A small, deterministic stand-in for a face encoder."""

    def __init__(self, dim: int = 32):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 4 * 4, dim),
        )

    def forward(self, x):
        return self.net(x / 255.0)


def _image(batch=2, size=32):
    torch.manual_seed(1)
    return torch.rand(batch, 3, size, size) * 255


def test_kernel_shapes_and_normalisation():
    for name in ("gaussian", "linear", "uniform"):
        kernel = build_kernel(name, size=5, sigma=3)
        assert kernel.shape == (3, 1, 5, 5), kernel.shape
        assert abs(float(kernel.sum()) - 3.0) < 1e-5  # three identical filters


def test_output_shape_and_range():
    encoder = ToyEncoder()
    pmt = PMT(encoder, eps=0.3, alpha=0.1, steps=5, img_size=(32, 32))
    x = _image()
    protected = pmt(x)
    assert protected.shape == x.shape
    assert protected.min() >= 0.0 and protected.max() <= 255.0


def test_linf_budget_is_respected():
    encoder = ToyEncoder()
    eps = 0.25
    pmt = PMT(encoder, eps=eps, alpha=0.2, steps=8, img_size=(32, 32))
    x = _image()
    protected = pmt(x)
    init = pmt.initialise(x)
    assert torch.all((protected - init).abs() <= eps * 255.0 + 1e-3)


def test_feature_alignment_improves():
    """The whole point: the protected image must match the original in feature space."""
    encoder = ToyEncoder()
    pmt = PMT(encoder, eps=0.5, alpha=0.05, steps=15, img_size=(32, 32), use_ti=False)
    x = _image()
    protected = pmt(x)

    with torch.no_grad():
        target = encoder(x)
        start = cos_similarity(encoder(pmt.initialise(x)), target).mean()
        end = cos_similarity(encoder(protected), target).mean()
    # correctness of the update direction: the loss must go down, not up
    assert end > start, (float(start), float(end))


def test_mr_pmt_accepts_several_encoders():
    encoders = [ToyEncoder(32), ToyEncoder(64)]
    pmt = PMT(encoders, eps=0.2, alpha=0.1, steps=3, img_size=(32, 32))
    assert len(pmt.encoders) == 2
    assert pmt(_image()).shape == (2, 3, 32, 32)


def test_rejects_bad_modes():
    encoder = ToyEncoder()
    for kwargs in ({"initial": "median_blur"}, {"augment": "mix2"}, {"loss": "l1"}):
        try:
            PMT(encoder, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print(f"ok  {name}")
    print("all tests passed")
