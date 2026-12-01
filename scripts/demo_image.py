#!/usr/bin/env python
"""Protect a single face image and save a side-by-side preview.

python scripts/demo_image.py --image path/to/face.jpg --auth_model MobileFace \
    --check_models IR50-Softmax ResNet50 --out demo.png
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from facebench import MODEL_NAMES, build_model, read_image  # noqa: E402
from pmt import PMT, cos_similarity, psnr, ssim  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--auth_model", default="MobileFace", choices=list(MODEL_NAMES))
    parser.add_argument("--check_models", nargs="*", default=["IR50-Softmax"], choices=list(MODEL_NAMES))
    parser.add_argument("--eps", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--initial", default="random_noise", choices=["random_noise", "random_blur", "random_sort"])
    parser.add_argument("--augment", default="random_noise", choices=["none", "random_noise", "random_affine", "mix"])
    parser.add_argument("--kernel_size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow_download", action="store_true")
    parser.add_argument("--out", default="demo.png")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)

    x = read_image(args.image).unsqueeze(0).to(args.device)
    print(f"[demo] image {args.image} -> {tuple(x.shape)}")

    auth, shape = build_model(args.auth_model, device=args.device, download=args.allow_download)
    pmt = PMT(auth, eps=args.eps, alpha=args.alpha, steps=args.steps,
              initial=args.initial, augment=args.augment,
              kernel_size=args.kernel_size, img_size=shape).to(args.device)
    print(f"[pmt] {pmt.extra_repr()}")

    protected = pmt(x).detach()
    print(f"[demo] PSNR={psnr(protected, x):.2f} dB   SSIM={ssim(protected, x):.3f}")

    with torch.no_grad():
        ref = auth(x)
        print(f"[demo] {args.auth_model:22s} cos(protected, original) = "
              f"{cos_similarity(auth(protected), ref).item():+.3f}")
        for name in args.check_models:
            if name == args.auth_model:
                continue
            model, _ = build_model(name, device=args.device, download=args.allow_download)
            print(f"[demo] {name:22s} cos(protected, original) = "
                  f"{cos_similarity(model(protected), model(x)).item():+.3f}")

    canvas = Image.new("RGB", (2 * x.shape[3] + 8, x.shape[2]), (255, 255, 255))
    for index, tensor in enumerate((x, protected)):
        array = tensor[0].clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        canvas.paste(Image.fromarray(array), (index * (x.shape[3] + 8), 0))
    canvas.save(args.out)
    print(f"[demo] saved {args.out}  (left: original, right: protected)")


if __name__ == "__main__":
    main()
