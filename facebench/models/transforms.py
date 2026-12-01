"""Input transforms applied by the face models.

PMT only needs the identity transform, but a couple of optional transforms
bit-depth reduction and random rescaling) are kept because the original
model wrapper dispatches on their names.

Adapted from the same public model zoo as ``face_model.py``; see
``THIRD_PARTY.md``.
"""

# Adapted from RobFR (https://github.com/ShawnXYang/Face-Robustness-Benchmark),
# Copyright (c) RobFR contributors, licensed under the Apache License 2.0.
# Modifications for pmt-face: checkpoint directory configurable, `six`
# dependency dropped, loader API tidied. See THIRD_PARTY.md.


from __future__ import annotations

import random

import torch
import torch.nn as nn


class DiffNone(nn.Module):
    def forward(self, x):
        return x


class DiffBitReduction(nn.Module):
    """Quantise pixel values to ``step_num`` levels (straight-through)."""

    def __init__(self, step_num: int = 8):
        super().__init__()
        self.step_num = step_num

    def forward(self, x):
        quantized = torch.clamp(torch.round(x / self.step_num) * self.step_num, min=0, max=255)
        return quantized + x - x.detach()


class DiffRandomization(nn.Module):
    """Random rescale + zero pad, as used by the "randomisation" baseline."""

    def __init__(self, scale_factor: float = 0.9):
        super().__init__()
        self.scale_factor = scale_factor
        random.seed(1234)

    def forward(self, x):
        ori_size = x.size()[-2:]
        scale = random.uniform(self.scale_factor, 1)
        x = nn.functional.interpolate(x, scale_factor=scale)
        new_size = x.size()[-2:]
        delta_h, delta_w = ori_size[0] - new_size[0], ori_size[1] - new_size[1]
        top = random.randint(0, delta_h + 1)
        left = random.randint(0, delta_w + 1)
        return nn.functional.pad(x, pad=(left, delta_w - left, top, delta_h - top), value=0)


transform_modules = {
    "None": DiffNone,
    "BitReduction": DiffBitReduction,
    "Randomization": DiffRandomization,
}
