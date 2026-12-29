"""PMT: Privacy Minimisation Transformation.

Reference implementation of the transformation proposed in

    Facial Data Minimization: Shallow Model as Your Privacy Filter
    Yuwen Pu, Jiahao Chen, Jiayu Pan, Diqun Yan, Xuhong Zhang, Shouling Ji
    IEEE Trans. Dependable and Secure Computing 22(5):5186-5202, 2025
    doi:10.1109/TDSC.2025.3563477  (preprint: arXiv:2310.15590)

The transformation replaces a facial image with an image whose embedding,
*under the authorised service model*, stays close to the embedding of the
original image, while the image itself is visually unrelated to the original.
Everything is done with a bounded, sign-gradient update inside an L-infinity
ball around the random initialisation, so no attacker model is ever used.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from .kernels import build_kernel

INIT_MODES = ("random_noise", "random_blur", "random_sort")
AUG_MODES = ("none", "random_noise", "random_affine", "mix")
LOSSES = ("mse", "cos")


class _FeatureTap:
    """Collects the output of the named modules during one forward pass."""

    def __init__(self, model: nn.Module, layers: Sequence[str]):
        self.model = model
        self.layers = list(layers)
        self.handles = []
        self.feats: list[torch.Tensor] = []

    def __enter__(self):
        for name, module in self.model.named_modules():
            if name in self.layers:
                self.handles.append(module.register_forward_hook(self._hook))
        return self

    def _hook(self, module, inputs, output):
        # 4-D feature maps are global-average-pooled; 2-D outputs (e.g. a final
        # linear layer such as ``net.fc`` in the ResNet hook list) are used as-is
        if output.dim() == 4:
            self.feats.append(output.mean(dim=(2, 3)))
        elif output.dim() == 2:
            self.feats.append(output)
        elif output.dim() == 3:
            self.feats.append(output.mean(dim=2))

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class PMT(nn.Module):
    """Turns ``x`` into ``PMT(x)``.

    Parameters
    ----------
    encoder:
        The authorised (shallow) service model, or a list of them for the
        multiple-restriction variant (MR-PMT).  Must map ``(B, 3, H, W)``
        images in ``[0, 255]`` to ``(B, D)`` embeddings.
    eps, alpha:
        L-infinity budget and step size, expressed as a fraction of
        ``max_bound - min_bound`` (i.e. ``eps=0.5`` means 127.5 pixel levels).
    steps:
        Number of sign-gradient iterations.
    loss:
        ``"mse"`` (Eq. 7 in the paper) or ``"cos"``.
    initial:
        ``random_noise`` (paper default), ``random_blur`` or ``random_sort``.
    augment:
        ``none``, ``random_noise`` (paper default), ``random_affine`` or ``mix``.
    use_ti:
        Convolve the gradient with a translation-invariant kernel.
    layers:
        Optional intermediate layer names for layer aggregation
        (e.g. ``["net.blocks.0"]``); ``None`` uses the final embedding.
    """

    def __init__(
        self,
        encoder,
        eps: float = 0.5,
        alpha: float = 0.05,
        steps: int = 30,
        loss: str = "mse",
        initial: str = "random_noise",
        augment: str = "random_noise",
        use_ti: bool = True,
        kernel: str = "gaussian",
        kernel_size: int = 3,
        kernel_sigma: int = 3,
        momentum_decay: float = 0.0,
        min_bound: float = 0.0,
        max_bound: float = 255.0,
        img_size: tuple = (112, 112),
        layers: Iterable[str] | None = None,
    ):
        super().__init__()
        if initial not in INIT_MODES:
            raise ValueError(f"initial must be one of {INIT_MODES}, got {initial!r}")
        if augment not in AUG_MODES:
            raise ValueError(f"augment must be one of {AUG_MODES}, got {augment!r}")
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")

        self.encoders = list(encoder) if isinstance(encoder, (list, tuple)) else [encoder]
        self.eps = eps * (max_bound - min_bound)
        self.alpha = alpha * (max_bound - min_bound)
        self.steps = steps
        self.loss = loss
        self.initial = initial
        self.augment_mode = augment
        self.use_ti = use_ti
        self.momentum_decay = momentum_decay
        self.min_bound = min_bound
        self.max_bound = max_bound
        self.layers = list(layers) if layers else None

        self.register_buffer("ti_kernel", torch.from_numpy(build_kernel(kernel, kernel_size, kernel_sigma)))
        self.random_affine = T.RandomAffine(0, (0.2, 0.2), (0.8, 1))
        self.random_crop = T.RandomResizedCrop(size=tuple(img_size), scale=(0.8, 1.0))

    # ------------------------------------------------------------------ init
    def initialise(self, x: torch.Tensor) -> torch.Tensor:
        if self.initial == "random_noise":
            return torch.full_like(x, 0.5 * self.max_bound)
        if self.initial == "random_blur":
            return TF.gaussian_blur(x, kernel_size=3, sigma=10)
        return x[torch.randperm(x.shape[0], device=x.device)]  # random_sort

    # ------------------------------------------------------------ augmented
    def augment(self, x: torch.Tensor) -> torch.Tensor:
        """Stack the identity view plus four augmented views -> ``(B*5, C, H, W)``."""
        if self.augment_mode == "none":
            views = [x, x, x, x]
        elif self.augment_mode == "random_noise":
            views = [
                torch.clamp(x + 0.03 * self.max_bound * torch.randn_like(x), self.min_bound, self.max_bound)
                for _ in range(4)
            ]
        elif self.augment_mode == "random_affine":
            views = [self.random_affine(x) for _ in range(4)]
        else:  # mix
            views = [
                TF.gaussian_blur(x, kernel_size=3),
                self.random_affine(x),
                self.random_crop(x),
                torch.clamp(x + 0.03 * self.max_bound * torch.randn_like(x), self.min_bound, self.max_bound),
            ]

        b, c, h, w = x.shape
        stacked = torch.stack([x, *views], dim=1)  # (B, 5, C, H, W)
        return stacked.reshape(b * 5, c, h, w)

    # ------------------------------------------------------------- features
    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Embedding per encoder, each averaged over the five augmentation views."""
        out = []
        for model in self.encoders:
            if self.layers:
                with _FeatureTap(model, self.layers) as tap:
                    model(self.augment(x))
                feat = torch.cat(tap.feats, dim=1)
            else:
                feat = model(self.augment(x))
            out.append(feat.view(x.shape[0], 5, -1).mean(dim=1))
        return out

    def _cost(self, x: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
        feat_x = self.features(x)
        feat_r = self.features(x_ref)
        total = x.new_zeros(())
        for fx, fr in zip(feat_x, feat_r):
            if self.loss == "mse":
                total = total + F.mse_loss(fr, fx)
            else:
                total = total + (1.0 - F.cosine_similarity(fr, fx, dim=1).abs().sum())
        return total

    # -------------------------------------------------------------- forward
    def forward(self, images: torch.Tensor, return_info: bool = False):
        device = images.device
        init = self.initialise(images).detach()
        refine = init.clone().to(device)
        momentum = torch.zeros_like(refine)

        for _ in range(self.steps):
            refine.requires_grad_(True)
            cost = self._cost(images, refine)
            grad = torch.autograd.grad(cost, refine)[0]

            if self.use_ti:
                grad = F.conv2d(grad, self.ti_kernel.to(device), stride=1, padding="same", groups=grad.shape[1])
            grad = grad / grad.abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
            grad = grad + momentum * self.momentum_decay
            momentum = grad

            refine = (refine.detach() - self.alpha * grad.sign())
            delta = torch.clamp(refine - init, -self.eps, self.eps)
            refine = torch.clamp(init + delta, self.min_bound, self.max_bound).detach().contiguous()

        if return_info:
            return refine, {"init": init, "steps": self.steps}
        return refine

    def extra_repr(self) -> str:
        return (
            f"eps={self.eps / (self.max_bound - self.min_bound):.3g}, "
            f"alpha={self.alpha / (self.max_bound - self.min_bound):.3g}, steps={self.steps}, "
            f"initial={self.initial}, augment={self.augment_mode}, "
            f"use_ti={self.use_ti}, loss={self.loss}, encoders={len(self.encoders)}"
        )
