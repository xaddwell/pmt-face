# Third-party components, in detail

Everything written for this repository (`pmt/`, `scripts/`, `tests/`, `facebench/data.py`,
`facebench/thresholds/`) is MIT — see [`LICENSE`](LICENSE).

## 1. Face-recognition model zoo — `facebench/models/` — **Apache-2.0**

Upstream: **[RobFR / Face-Robustness-Benchmark](https://github.com/ShawnXYang/Face-Robustness-Benchmark)**
(`[58]` in the paper), licensed under the **Apache License 2.0**. The full licence text is in
[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) and the file-level attribution sits in the
header of each copied file.

| file | upstream | status |
|---|---|---|
| `mobile_face.py`, `ir50.py`, `arcface.py`, `resnet.py`, `mobilenet.py` | `RobFR/networks/*.py` | copied, renamed, `shape`/`reshape` fix |
| `face_model.py`, `transforms.py` | `RobFR/networks/{FaceModel,transform}.py` | copied and modified (checkpoint dir, no `six`, no DiffJPEG) |
| `facebench/data.py` | `RobFR/dataset/{base,lfw,cfp}.py` | rewritten, pair-file conventions kept |

Changes are listed file by file in [`docs/model_zoo.md`](docs/model_zoo.md#1-the-code), as
required by Apache-2.0 §4(b).

**Weights are not redistributed.** They are downloaded, at the user's request, from the public
mirror that RobFR itself points at (`ml.cs.tsinghua.edu.cn/~{dingcheng,zihao}/ckpts/...`). They
are the output of the authors' own training on CASIA-WebFace; no licence is granted for them by
this repository. See [`docs/model_zoo.md`](docs/model_zoo.md#2-the-weights) for the per-model URL
table.

## 2. Calibrated verification thresholds — `facebench/thresholds/`

`COS_THRESHOLD_{LFW,AgeDB30,CALFW,CFP}.json` hold the per-model verification thresholds and clean
accuracies at the operating point used for the reported numbers. They were computed by the
authors of this repository and are MIT like the rest.

## 3. Not redistributed

- **Datasets**: LFW, AgeDB-30, CALFW, CFP-FF each have a research licence that forbids
  redistribution. [`docs/prepare_data.md`](docs/prepare_data.md) explains where to request them
  and how to produce the 112×112 crops the code expects.
- **Model weights**: see above.
- **Images**: no face images are committed to this repository — not even the demo output.
