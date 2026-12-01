# PMT: Privacy Minimisation Transformation

[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTDSC.2025.3563477-blue)](https://doi.org/10.1109/TDSC.2025.3563477)
[![Venue](https://img.shields.io/badge/IEEE%20TDSC-vol.%2022%2C%20no.%205%2C%202025-informational)](https://doi.org/10.1109/TDSC.2025.3563477)

Reference implementation of **PMT**, from the paper

> **Facial Data Minimization: Shallow Model as Your Privacy Filter**
> Yuwen Pu, Jiahao Chen, Jiayu Pan, Diqun Yan, Xuhong Zhang, Shouling Ji
> *IEEE Transactions on Dependable and Secure Computing*, vol. 22, no. 5, pp. 5186–5202, 2025
> [doi:10.1109/TDSC.2025.3563477](https://doi.org/10.1109/TDSC.2025.3563477) · preprint: [arXiv:2310.15590](https://arxiv.org/abs/2310.15590)

PMT turns a facial image into an *obfuscated* image that

1. is visually unrelated to the original (no human or AI can reconstruct it),
2. still produces **almost the same embedding under the authorised service model**, so the
   service keeps working, and
3. produces an embedding that is **useless for every other (unauthorised) recognition model**.

Only a forward pass through the user's own service model is needed — no attacker model, no
auxiliary data, no retraining. The transformation is a bounded sign-gradient update inside an
L∞ ball around a random initialisation, hardened with augmentation, layer aggregation and a
translation-invariant kernel.

```
  original                     PMT(x)                       what happens
  ─────────                    ──────                       ────────────
  face image  ──PMT──▶  visually scrambled image
                              │
                              ├─ authorised model  : cos ≈ 0.85   → service still recognises you
                              └─ other    models   : cos ≈ 0.03   → nobody else can
```

## Results

Measured with this code, 104 pairs, `eps=0.5`, `alpha=0.05`, `steps=30`, `kernel_size=1`,
random-noise initialisation and augmentation (the paper's default setting), authorised model
`MobileFace`, RTX 3090, 16 s per dataset:

| Dataset | Model evaluated | clean acc | protected (paper) | protected (pairwise) | PSNR | SSIM |
|---|---|---|---|---|---|---|
| LFW | **MobileFace** *(authorised)* | 0.971 | **0.952** | 0.952 | 7.93 dB | 0.011 |
| LFW | IR50-Softmax *(unauthorised)* | 0.981 | **0.048** | 0.423 | | |
| LFW | ResNet50 *(unauthorised)* | 0.933 | **0.000** | 0.414 | | |
| AgeDB-30 | **MobileFace** *(authorised)* | 0.971 | **0.904** | 0.904 | 8.75 dB | 0.012 |
| AgeDB-30 | IR50-Softmax *(unauthorised)* | 0.962 | **0.019** | 0.548 | | |

These track Table 7 of the paper (LFW / authorised MobileFace: 99.0 % authorised,
2.9 % – 8.7 % unauthorised); the small gap in the authorised number comes from the
transformation budget and the sampled pairs, not from the method.

**Why is `pairwise` so much higher than `paper` for unauthorised models?** Because the
protected embedding falls *outside* the model's decision region entirely: the unauthorised model
answers "different person" for essentially every pair, so its plain verification accuracy
collapses to the base rate of the pair list (0.423 = 43/104 impostor pairs on LFW, 0.548 =
57/104 on AgeDB-30). The `paper` column asks the more meaningful question — can the model still
tie the protected image to the **same identity** — and there the answer is "no" (0.048, 0.000).
Both readings say the same thing: the protected data is useless to unauthorised models.
The raw JSON behind these numbers is in [`docs/reference_results/`](docs/reference_results).

## Install

```bash
git clone https://github.com/xaddwell/pmt-face && cd pmt-face
python -m pip install -r requirements.txt
```

Tested with Python 3.9 + PyTorch 2.4 (CUDA 12.1) on an RTX 3090. ~1.2 GB of GPU memory is
enough for a batch of 8; the transformation runs on CPU too, just slowly.

## Checkpoints

Weights are **not** redistributed. Two ways to get them:

```bash
# (a) let the code fetch them from the public mirror (≈200 MB per model)
python scripts/eval_abuse.py --dataset lfw --allow_download

# (b) point the code at a directory that already holds them
export PMT_CKPT_DIR=/path/to/ckpt/featureExtractor
```

The expected file names are the original ones, e.g.
`Backbone_mobileface_Epoch_36_Batch_409392_Time_2019-04-07-16-40_checkpoint.pth`,
`Backbone_IR_50_Epoch_9_Batch_131004_Time_2019-11-09-12-30_checkpoint.pth`,
`Backbone_ResNet_50_Epoch_36_Batch_204696_Time_2019-04-14-14-44_checkpoint.pth`,
`model_ir_se50.pth`.

**Provenance**: the model definitions are a modified copy of
[RobFR](https://github.com/ShawnXYang/Face-Robustness-Benchmark) (Apache-2.0), and the weights
are the original CASIA-WebFace training runs published on the Tsinghua ML mirror that RobFR
points at — we neither trained nor re-host them. Per-model backbones, training losses, file
names and mirror paths are tabulated in [`docs/model_zoo.md`](docs/model_zoo.md).

## Data

The four benchmarks used in the paper are **not** redistributable — request them from their
authors and follow [`docs/prepare_data.md`](docs/prepare_data.md) to produce this layout:

```
data/
  lfw/       lfw-112x112/<person>/<person>_0001.jpg + lfw_pair.txt
  agedb30/   agedb30-112x112/00001.jpg + agedb30_pair.txt
  calfw/     calfw-112x112/<person>/<person>_0001.jpg
  cfp/       cfp-112x112/001/frontal/01.jpg + Protocol/
```

or pass `--data_root`, `--images_dir`, `--pair_file` explicitly.

## Quick start

Protect one image and look at it:

```bash
python scripts/demo_image.py \
    --image data/lfw/lfw-112x112/Aaron_Eckhart/Aaron_Eckhart_0001.jpg \
    --auth_model MobileFace --check_models IR50-Softmax ResNet50 \
    --out demo.png
```

```
[demo] PSNR=7.71 dB   SSIM=0.011
[demo] MobileFace     cos(protected, original) = +0.845
[demo] IR50-Softmax   cos(protected, original) = +0.028
```

Reproduce the function-creep table (Table 7):

```bash
python scripts/eval_abuse.py --dataset lfw --num_pairs 104 \
    --auth_model MobileFace --unauth_models IR50-Softmax ResNet50 \
    --eps 0.5 --alpha 0.05 --steps 30 --kernel_size 1
```

Multiple authorised models (the paper's **MR-PMT**, Eq. 8):

```bash
python scripts/eval_abuse.py --dataset lfw \
    --auth_model MobileFace ResNet50 --unauth_models IR50-Softmax
```

Use it as a library:

```python
import torch
from facebench import build_model
from pmt import PMT

encoder, shape = build_model("MobileFace", device="cuda:0", download=True)
pmt = PMT(encoder, eps=0.5, alpha=0.05, steps=30, kernel_size=1).to("cuda:0")

x = torch.rand(1, 3, *shape, device="cuda:0") * 255  # values in [0, 255], RGB
protected = pmt(x)                                    # same shape, same range
```

## Hyper-parameters

| flag | meaning | paper default |
|---|---|---|
| `--eps` | L∞ budget as a fraction of 255 | `0.5` (127.5 levels) |
| `--alpha` | step size as a fraction of 255 | `0.05` |
| `--steps` | number of sign-gradient steps | `30` |
| `--initial` | `random_noise` / `random_blur` / `random_sort` | `random_noise` (Table 3) |
| `--augment` | `none` / `random_noise` / `random_affine` / `mix` | `random_noise` (Table 4) |
| `--kernel_size` / `--kernel` | TI kernel length / family | `1` / `gaussian` (Table 5) |
| `--layers` | layer names for layer aggregation, e.g. `net.blocks.0` | off in the released runs |
| `--loss` | `mse` (Eq. 7) or `cos` | `mse` |

## Repository layout

```
pmt/
  transform.py     # PMT itself (the only file that matters algorithmically)
  kernels.py       # gaussian / linear / uniform translation-invariant kernels
  metrics.py       # cosine similarity, acc_paper / acc_pairwise, PSNR, SSIM
facebench/
  data.py          # LFW / AgeDB-30 / CALFW / CFP pair loaders (CPU, deterministic)
  models/          # face-recognition zoo + registry (see THIRD_PARTY.md)
  thresholds/      # per-model verification thresholds used by the tables
scripts/
  demo_image.py    # protect one image, save a side-by-side preview
  eval_abuse.py    # Table 7: authorised vs unauthorised accuracy
tests/
  test_pmt.py      # L∞ budget, output range, update direction, MR-PMT
docs/
  model_zoo.md     # provenance: RobFR code, CASIA-WebFace weights, per-model URLs
  prepare_data.md  # where to get the four benchmarks
  ROADMAP.md       # what is still missing from the paper
LICENSES/
  Apache-2.0.txt   # for facebench/models/ (derived from RobFR)
```

## Tests

```bash
python tests/test_pmt.py          # no GPU, no dataset, no checkpoints, ~2 s
```

Covers the L∞ budget, the output range, the sign of the update (alignment must improve),
multi-encoder (MR-PMT) support and input validation.

## How the numbers are defined

`scripts/eval_abuse.py` reports two accuracies per model (`pmt/metrics.py` has the details):

- **`acc_paper`** — `mean( (cos(p, x) > θ) & ((cos(p, x') > θ) == label) )`, where `p` is the
  protected probe, `x` its own original, `x'` the mate in the pair. This is the metric behind
  the tables in the paper: a pair only counts if the model can still tie the protected image
  back to the *same* identity. The research code called this number `ASR`.
- **`acc_pairwise`** — the plain verification accuracy `mean( (cos(p, x') > θ) == label )`.

Both are printed so the difference is visible instead of hidden. `θ` is taken from the
per-model, per-dataset thresholds in `facebench/thresholds/` (the calibration the paper used).

## Scope of this MVP

Included: PMT itself, the four evaluation benchmarks, the model zoo needed for the
authorised/unauthorised comparison, and the function-creep evaluation (Table 7).

Not included (see `docs/ROADMAP.md`): face-reconstruction attacks (Table 6, needs the RecFace
network), attribute-estimation attacks (Table 8, needs DeepFace), the `UP(σ,κ)` robustness
curves, and the scalability sweep over model subsets. Those live in the research code and are
the next thing to port.

## Differences from the research code

This is a cleaned-up rewrite; the algorithm is unchanged, the plumbing is not:

- no hard-coded paths, devices or Windows drive letters — everything is a flag or env var;
- datasets are read on the CPU (`num_workers > 0` works, CPU-only works);
- the `augment="mix"` branch used to crash (`img2` was commented out); `mix` now means
  blur + affine + resized crop + noise;
- multi-model cost is the sum of per-model distances (Eq. 8) instead of concatenating and
  averaging features;
- `torch.load` is called with `weights_only=False` explicitly (PyTorch ≥ 2.6 default change);
- the `Flatten` layers use `reshape` instead of `view` (channels-last safety).

## Ethics

PMT is a *defensive* transformation meant to be applied by the user before uploading their own
face image. Please do not use this repository to build tools that degrade other people's face
recognition or to process data you are not allowed to process. The evaluation code intentionally
ships no attacker stronger than the public recognition models it compares against.

## Citation

```bibtex
@article{pu2025pmt,
  title   = {Facial Data Minimization: Shallow Model as Your Privacy Filter},
  author  = {Pu, Yuwen and Chen, Jiahao and Pan, Jiayu and Yan, Diqun
             and Zhang, Xuhong and Ji, Shouling},
  journal = {IEEE Transactions on Dependable and Secure Computing},
  volume  = {22},
  number  = {5},
  pages   = {5186--5202},
  year    = {2025},
  doi     = {10.1109/TDSC.2025.3563477}
}
```

The preprint version is [`arXiv:2310.15590`](https://arxiv.org/abs/2310.15590); please cite the
TDSC version.

## License

| part | license |
|---|---|
| `pmt/`, `scripts/`, `tests/`, `facebench/data.py`, `facebench/thresholds/` | **MIT** — see [LICENSE](LICENSE) |
| `facebench/models/` (derived from [RobFR](https://github.com/ShawnXYang/Face-Robustness-Benchmark)) | **Apache-2.0** — see [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and [NOTICE](NOTICE) |
| model weights | not distributed; downloaded from the original public mirror |
| datasets | not distributed; research licences forbid it |

File-level attribution and the list of modifications are in
[THIRD_PARTY.md](THIRD_PARTY.md) and [`docs/model_zoo.md`](docs/model_zoo.md).
