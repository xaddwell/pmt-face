"""PMT: Privacy Minimisation Transformation.

IEEE TDSC 22(5):5186-5202, 2025 — doi:10.1109/TDSC.2025.3563477
"""

from .kernels import build_kernel
from .metrics import acc_pairwise, acc_paper, cos_similarity, psnr, ssim
from .transform import PMT

__all__ = [
    "PMT",
    "build_kernel",
    "cos_similarity",
    "acc_paper",
    "acc_pairwise",
    "psnr",
    "ssim",
]

__version__ = "0.1.0"
