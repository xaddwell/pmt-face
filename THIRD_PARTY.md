# Third-party components

The MIT license in `LICENSE` covers the PMT code written for this repository
(`pmt/`, `facebench/data.py`, `facebench/models/face_model.py`, `scripts/`).

Two pieces are **not** originally ours:

## 1. Face-recognition model zoo — `facebench/models/`

`mobile_face.py`, `ir50.py`, `arcface.py`, `resnet.py`, `mobilenet.py` and the
`FaceModel` wrapper are adapted from the public face-recognition model zoo that
this project was built on (the same one used by RobFR-style benchmarks). Only
three things were changed: the checkpoint directory is configurable
(`$PMT_CKPT_DIR`), the checkpoint loader no longer requires `six`, and the
`Flatten` layers use `reshape` instead of `view`.

The pre-trained weights are **not** redistributed here. They are downloaded
from the public mirror referenced in the model definitions
(`ml.cs.tsinghua.edu.cn`). Rights in the model code and weights remain with
their original authors; if you believe attribution is missing, please open an
issue and it will be corrected.

## 2. Calibrated verification thresholds — `facebench/thresholds/`

`COS_THRESHOLD_{LFW,AgeDB30,CALFW,CFP}.json` hold the per-model verification
thresholds (and clean accuracies) at the operating point used for the reported
numbers. They were computed by the authors on the corresponding evaluation
sets and are released here for reproducibility.

## Not redistributed: datasets and weights

LFW, AgeDB-30, CALFW and CFP-FF are research datasets with their own licenses
that forbid redistribution. `docs/prepare_data.md` explains where to request
them and how to prepare the 112×112 crops the code expects.
