"""Translation-invariant convolution kernels (gaussian / linear / uniform)."""

from __future__ import annotations

import numpy as np
from scipy import stats

KERNELS = ("gaussian", "linear", "uniform")


def gaussian_kernel(size: int = 15, sigma: int = 3) -> np.ndarray:
    x = np.linspace(-sigma, sigma, size)
    kernel_1d = stats.norm.pdf(x)
    kernel = np.outer(kernel_1d, kernel_1d)
    return kernel / kernel.sum()


def linear_kernel(size: int = 15) -> np.ndarray:
    kernel_1d = 1 - np.abs(np.linspace((-size + 1) / 2, (size - 1) / 2, size) / (size + 1) * 2)
    kernel = np.outer(kernel_1d, kernel_1d)
    return kernel / kernel.sum()


def uniform_kernel(size: int = 15) -> np.ndarray:
    return np.ones((size, size), dtype=np.float64) / (size * size)


def build_kernel(name: str = "gaussian", size: int = 3, sigma: int = 3) -> np.ndarray:
    """Return a ``(3, 1, size, size)`` depth-wise kernel for an RGB image."""
    if name == "gaussian":
        kernel = gaussian_kernel(size, sigma)
    elif name == "linear":
        kernel = linear_kernel(size)
    elif name == "uniform":
        kernel = uniform_kernel(size)
    else:
        raise ValueError(f"unknown kernel {name!r}; choose from {KERNELS}")
    # (3, size, size) -> (3, 1, size, size): one filter per colour channel
    return np.expand_dims(np.stack([kernel] * 3), 1).astype(np.float32)
