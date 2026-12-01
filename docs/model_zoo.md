# Where the face-recognition models come from

Everything in `facebench/models/` is a **modified copy of RobFR**, and every weight file is
**downloaded from the public mirror that RobFR points at**. Nothing here was trained or
redistributed by us.

## 1. The code

- Upstream: [ShawnXYang/Face-Robustness-Benchmark](https://github.com/ShawnXYang/Face-Robustness-Benchmark)
  ("RobFR: An adversarial robustness evaluation library on face recognition"),
  which is the `[58]` reference of the paper.
- License: **Apache License 2.0** (`LICENSES/Apache-2.0.txt`).
- Origin in RobFR: `RobFR/networks/{FaceModel,MobileFace,IR,ArcFace,ResNet,Mobilenet,transform}.py`
  and `RobFR/networks/DiffJPEG/`.

What changed when the files were brought here:

| pmt-face | RobFR | change |
|---|---|---|
| `face_model.py` | `networks/FaceModel.py` | checkpoint directory from `$PMT_CKPT_DIR`, `six` dropped, `torch.load` pinned, loader API tidied |
| `mobile_face.py`, `ir50.py`, `arcface.py`, `resnet.py`, `mobilenet.py` | `networks/*.py` | module renamed to snake_case, Apache header added, `Flatten` uses `reshape` instead of `view` (channels-last crash on PyTorch ≥ 2) |
| `transforms.py` | `networks/transform.py` | `DiffJPEG` transform dropped (it pulled in a vendored JPEG layer we do not need), `DiffNone` / `DiffBitReduction` / `DiffRandomization` kept |
| `facebench/data.py` | `dataset/{base,lfw,cfp}.py` | rewritten: CPU image loading, deterministic pair sampling, no CUDA inside `Dataset.__getitem__`. The pair-file conventions are RobFR's. |

RobFR's own code descends from the Tsinghua face-recognition training code: the
`Backbone_*_checkpoint.pth` naming and the `IR-50` / `MobileFaceNet` backbones are the
training logs of that code base.

## 2. The weights

The checkpoints are hosted on the Tsinghua ML group's public mirror, under two accounts that
the RobFR authors used (`~dingcheng`, `~zihao`). **We do not redistribute them**; the code
fetches the same URL that RobFR fetches.

All models are **trained on CASIA-WebFace** ([69] in the paper; 10 575 identities, ~0.5 M
images, aligned and cropped to 112×112 by MTCNN).

| name in this repo | backbone | training loss | checkpoint file | mirror |
|---|---|---|---|---|
| `MobileFace` | MobileFaceNet `[64]` | softmax (CosFace-style margin head) | `Backbone_mobileface_Epoch_36_Batch_409392_Time_2019-04-07-16-40_checkpoint.pth` | `~dingcheng/ckpts/face_models/model7/` |
| `Mobilenet` | MobileNet v1 `[67]` (stride 2) | softmax | `Backbone_Mobilenet_Epoch_125_Batch_710750_Time_2019-04-14-18-15_checkpoint.pth` | `~dingcheng/ckpts/face_models/model11/` |
| `ResNet50` | ResNet-50 `[68]` | softmax | `Backbone_ResNet_50_Epoch_36_Batch_204696_Time_2019-04-14-14-44_checkpoint.pth` | `~dingcheng/ckpts/face_models/model13/` |
| `ArcFace` | IR-SE50 `[65]` | ArcFace | `model_ir_se50.pth` | `~dingcheng/ckpts/` |
| `IR50-Softmax` | IR-50 | softmax | `Backbone_IR_50_Epoch_9_Batch_131004_Time_2019-11-09-12-30_checkpoint.pth` | `~dingcheng/ckpts/face_models/IR50_Softmax/` |
| `IR50-CosFace` | IR-50 | CosFace | `Backbone_IR_50_Epoch_11_Batch_160116_Time_2019-11-09-10-02_checkpoint.pth` | `~dingcheng/ckpts/face_models/IR50_CosFace/` |
| `IR50-ArcFace` | IR-50 | ArcFace | `Backbone_IR_50_Epoch_11_Batch_160116_Time_2019-11-09-09-42_checkpoint.pth` | `~dingcheng/ckpts/face_models/IR50_ArcFace/` |
| `IR50-SphereFace` | IR-50 | SphereFace `[66]` | `Backbone_IR_50_Epoch_11_Batch_160116_Time_2019-11-09-10-45_checkpoint.pth` | `~dingcheng/ckpts/face_models/IR50_SphereFace/` |
| `IR50-Am` | IR-50 | AM-Softmax | `Backbone_IR_50_Epoch_3_Batch_43668_Time_2019-11-12-08-30_checkpoint.pth` | `~dingcheng/ckpts/face_models/IR50_Am/` |

The wrapper still knows the rest of the RobFR zoo — adversarially trained (`PGD_IR50_*`,
`TRADES_IR50_*`) and CASIA-trained (`CASIA_IR50_*`) variants — they are just not registered
in `facebench/models/__init__.py`. Adding one is a two-line change.

The per-model verification thresholds in `facebench/thresholds/` were **computed by us** on the
four evaluation sets; they are not part of RobFR.

## 3. Things that bite if you swap models in

- **Input range**: `(B, 3, 112, 112)` float, values in `[0, 255]`, RGB. No mean/std
  normalisation at load time — MobileNet does `(x - 127.5) / 128` internally, the others do not.
- **Channel order**: MobileFace, MobileNet, ResNet50 and the plain `IR50-*` models were trained
  on **BGR**; the wrapper flips channels for them (`channel = "bgr"`). `ArcFace` and the
  `PGD_*` / `TRADES_*` / `CASIA_*` variants are RGB. Getting this wrong silently costs ~3 % accuracy.
- **Embeddings** are L2-normalised by `FaceModel.forward` (with the epsilon *outside* the square
  root, exactly like RobFR, so numbers stay comparable with the paper).
- **Weights licence**: the mirror serves the files without an explicit licence. We treat them as
  "download from the original authors", not as redistributable assets. If you mirror them
  yourself, ask the original authors first.
