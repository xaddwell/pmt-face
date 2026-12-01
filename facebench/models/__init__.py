"""Face-recognition model registry.

Only the models used in the paper are exposed here:

    MobileFace, MobleNet, ResNet50, ArcFace, IR50-{Softmax,CosFace,ArcFace,SphereFace,Am}

All of them return an L2-normalised 512-d embedding for a ``(B, 3, 112, 112)``
RGB tensor with values in ``[0, 255]`` (each backbone applies its own
pre-processing internally, exactly like the original code base did).

The definitions are a modified copy of RobFR (Apache-2.0); the weights come
from the public Tsinghua mirror that RobFR points at. See ``docs/model_zoo.md``
for the per-model table and ``THIRD_PARTY.md`` for the licence bookkeeping.
"""

from __future__ import annotations

from .arcface import ArcFace
from .face_model import FaceModel, ckpt_dir
from .ir50 import IR
from .mobile_face import MobileFace
from .mobilenet import Mobilenet
from .resnet import resnet

IMG_SHAPE = (112, 112)

#: model name -> constructor
MODEL_ZOO = {
    "MobileFace": MobileFace,
    "Mobilenet": Mobilenet,
    "ResNet50": lambda **kw: resnet(depth=50, **kw),
    "ArcFace": ArcFace,
    "IR50-Softmax": lambda **kw: IR(loss="Softmax", **kw),
    "IR50-CosFace": lambda **kw: IR(loss="CosFace", **kw),
    "IR50-ArcFace": lambda **kw: IR(loss="ArcFace", **kw),
    "IR50-SphereFace": lambda **kw: IR(loss="SphereFace", **kw),
    "IR50-Am": lambda **kw: IR(loss="Am", **kw),
}

MODEL_NAMES = tuple(MODEL_ZOO)


def build_model(name: str, device: str = "cuda:0", download: bool = True):
    """Return ``(model, img_shape)`` for ``name``."""
    if name not in MODEL_ZOO:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(MODEL_NAMES)}")
    model = MODEL_ZOO[name](device=device, download=download)
    model.eval()
    return model, IMG_SHAPE


__all__ = ["FaceModel", "MODEL_ZOO", "MODEL_NAMES", "IMG_SHAPE", "build_model", "ckpt_dir"]
