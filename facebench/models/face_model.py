"""Face embedding wrapper used by the PMT experiments.

The model definitions in this package are adapted from the public
face-recognition model zoo this project was originally built on top of
(see ``THIRD_PARTY.md``).  This file only changes *where the weights live*:

    $PMT_CKPT_DIR (default: ~/.cache/pmt-face/ckpt)

If a weight file is missing and ``download=True``, it is fetched from the
public mirror referenced by the original model definition.
"""

# Adapted from RobFR (https://github.com/ShawnXYang/Face-Robustness-Benchmark),
# Copyright (c) RobFR contributors, licensed under the Apache License 2.0.
# Modifications for pmt-face: checkpoint directory configurable, `six`
# dependency dropped, loader API tidied. See THIRD_PARTY.md.


from __future__ import annotations

import os
import urllib.request

import torch
import torch.nn as nn

from .transforms import transform_modules

DEFAULT_CKPT_DIR = os.path.join(os.path.expanduser("~"), ".cache", "pmt-face", "ckpt")


def ckpt_dir() -> str:
    path = os.environ.get("PMT_CKPT_DIR", DEFAULT_CKPT_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def _download(url: str, dst: str) -> None:
    tmp = dst + ".part"
    print(f"[pmt-face] downloading {os.path.basename(dst)}")
    print(f"[pmt-face]   from {url}")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)


def load_checkpoint(net: nn.Module, url: str, download: bool = True) -> nn.Module:
    name = url.split("/")[-1]
    path = os.path.join(ckpt_dir(), name)
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(
                f"checkpoint not found: {path}\n"
                f"  put the file there, or set PMT_CKPT_DIR, or allow download"
            )
        _download(url, path)

    try:  # torch>=1.13 understands weights_only, older versions do not
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    net.load_state_dict(state)
    return net


def get_model(url: str, net: nn.Module, device: str = "cuda", download: bool = True) -> nn.Module:
    net = load_checkpoint(net, url, download=download)
    net.to(device).eval()
    return net


class FaceModel(nn.Module):
    """Wraps a backbone and returns an L2-normalised embedding."""

    def __init__(self, url, net, **kwargs):
        super().__init__()
        self.net = net
        self.net = get_model(
            net=net,
            url=url,
            device=kwargs.get("device", "cuda:0"),
            download=kwargs.get("download", True),
        )
        print(f"[pmt-face] loaded {url.split('/')[-1]}")
        self.out_dims = kwargs.get("embedding_size", 512)
        self.channel = kwargs.get("channel", "rgb")
        self.transform_module = transform_modules[kwargs.get("transform", "None")]()
        self.iter = 10 if kwargs.get("transform", "None") == "Randomization" else 1

    def forward(self, x, use_prelogits=False):
        x_transform = [self.transform_module(x) for _ in range(self.iter)]
        x_transform = torch.cat(x_transform).contiguous()
        if self.channel == "bgr":
            x_transform = torch.flip(x_transform, dims=[1])
        feat = self.net(x_transform)
        if use_prelogits:
            return feat
        # NOTE: identical normalisation to the one used for the reported
        # numbers (eps sits *outside* the square root).
        feat = feat / torch.sqrt(torch.sum(feat ** 2, dim=1, keepdim=True) + 1e-5)
        return feat.view(x.shape[0], self.iter, -1).mean(dim=1)

    @torch.no_grad()
    def embed(self, x):
        return self.forward(x)
