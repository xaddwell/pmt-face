#!/usr/bin/env python
"""Defence against data abuse (Table 7 in the paper).

Protect the probe image of every pair with PMT using the authorised service
model, then measure the verification accuracy of the authorised model and of
one or more unauthorised models on the protected data.

Example
-------
python scripts/eval_abuse.py --dataset lfw --num_pairs 104 \
    --auth_model MobileFace --unauth_models IR50-Softmax ResNet50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from facebench import MODEL_NAMES, PairDataset, build_model, build_pairs, ckpt_dir  # noqa: E402
from pmt import PMT, cos_similarity, psnr, ssim  # noqa: E402
from pmt.metrics import VerificationStats  # noqa: E402

THRESHOLDS = {
    "lfw": "COS_THRESHOLD_LFW.json",
    "agedb30": "COS_THRESHOLD_AgeDB30.json",
    "calfw": "COS_THRESHOLD_CALFW.json",
    "cfp": "COS_THRESHOLD_CFP.json",
}


def load_threshold(dataset: str, model: str) -> float:
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "facebench", "thresholds", THRESHOLDS[dataset])
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    if model not in table:
        raise KeyError(f"no calibrated threshold for {model!r} on {dataset}; known: {', '.join(table)}")
    return float(table[model]["threshold"])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="lfw", choices=list(THRESHOLDS))
    parser.add_argument("--data_root", default=os.environ.get("PMT_DATA_ROOT", "data"),
                        help="root that contains lfw/, agedb30/, calfw/, cfp/ (default: $PMT_DATA_ROOT or ./data)")
    parser.add_argument("--images_dir", default=None, help="override the image directory")
    parser.add_argument("--pair_file", default=None, help="override the pair list / CFP protocol directory")
    parser.add_argument("--num_pairs", type=int, default=104, help="evaluated pairs (paper uses 104)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--auth_model", nargs="+", default=["MobileFace"],
                        choices=list(MODEL_NAMES), help="authorised service model(s); >1 enables MR-PMT")
    parser.add_argument("--unauth_models", nargs="+", default=["IR50-Softmax"], choices=list(MODEL_NAMES),
                        help="models the protected data should be useless for")

    group = parser.add_argument_group("PMT")
    group.add_argument("--eps", type=float, default=0.5, help="L_inf budget as a fraction of 255")
    group.add_argument("--alpha", type=float, default=0.05, help="step size as a fraction of 255")
    group.add_argument("--steps", type=int, default=30, help="number of sign-gradient steps")
    group.add_argument("--loss", default="mse", choices=["mse", "cos"])
    group.add_argument("--initial", default="random_noise", choices=["random_noise", "random_blur", "random_sort"])
    group.add_argument("--augment", default="random_noise", choices=["none", "random_noise", "random_affine", "mix"])
    group.add_argument("--use_ti", action="store_true", default=True)
    group.add_argument("--no_ti", dest="use_ti", action="store_false")
    group.add_argument("--kernel", default="gaussian", choices=["gaussian", "linear", "uniform"])
    group.add_argument("--kernel_size", type=int, default=1, help="paper uses 1")
    group.add_argument("--kernel_sigma", type=int, default=3)
    group.add_argument("--layers", nargs="+", default=None,
                       help="intermediate layer names for layer aggregation, e.g. net.blocks.0")

    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow_download", action="store_true", help="download missing checkpoints")
    parser.add_argument("--out", default="results", help="directory for the JSON summary")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    print(f"[eval] device={args.device}  ckpt_dir={ckpt_dir()}")

    thresholds = {}
    authorised = []
    for name in args.auth_model:
        model, shape = build_model(name, device=args.device, download=args.allow_download)
        authorised.append(model)
        thresholds[name] = load_threshold(args.dataset, name)
        print(f"[eval] authorised   {name:22s} (th={thresholds[name]:.4f})")

    unauthorised = []
    for name in args.unauth_models:
        model, _ = build_model(name, device=args.device, download=args.allow_download)
        unauthorised.append(model)
        thresholds[name] = load_threshold(args.dataset, name)
        print(f"[eval] unauthorised {name:22s} (th={thresholds[name]:.4f})")

    pairs = build_pairs(args.dataset, args.data_root, args.images_dir, args.pair_file,
                        num_pairs=args.num_pairs, seed=args.seed)
    print(f"[eval] {args.dataset}: {pairs.stats()}")
    loader = DataLoader(PairDataset(pairs), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)

    pmt = PMT(
        authorised,
        eps=args.eps, alpha=args.alpha, steps=args.steps, loss=args.loss,
        initial=args.initial, augment=args.augment, use_ti=args.use_ti,
        kernel=args.kernel, kernel_size=args.kernel_size, kernel_sigma=args.kernel_sigma,
        img_size=(112, 112), layers=args.layers,
    ).to(args.device)
    print(f"[pmt] {pmt.extra_repr()}")

    models = authorised + [m for m in unauthorised if m not in authorised]
    names = list(dict.fromkeys(args.auth_model + args.unauth_models))
    protected = {name: VerificationStats(name, thresholds[name]) for name in names}
    clean = {name: VerificationStats(name, thresholds[name]) for name in names}

    started = time.time()
    psnr_values, ssim_values = [], []
    for step, (x1, x2, label) in enumerate(loader):
        x1 = x1.to(args.device)
        x2 = x2.to(args.device)
        label = label.to(args.device)

        protected_x1 = pmt(x1).detach()
        psnr_values.append(psnr(protected_x1, x1))
        ssim_values.append(ssim(protected_x1, x1))

        with torch.no_grad():
            for name, model in zip(names, models):
                emb_p = model(protected_x1)
                emb_1 = model(x1)
                emb_2 = model(x2)
                protected[name].update(cos_similarity(emb_p, emb_1),
                                       cos_similarity(emb_p, emb_2), label)
                clean[name].update(cos_similarity(emb_1, emb_1),
                                   cos_similarity(emb_1, emb_2), label)
        print(f"[eval] batch {step + 1}/{len(loader)}  ({time.time() - started:.0f}s)", flush=True)

    summary = {
        "dataset": args.dataset,
        "pairs": pairs.stats(),
        "config": vars(args),
        "psnr_mean": round(float(sum(psnr_values) / len(psnr_values)), 3),
        "ssim_mean": round(float(sum(ssim_values) / len(ssim_values)), 4),
        "protected": [protected[n].summary() for n in names],
        "clean": [clean[n].summary() for n in names],
        "runtime_sec": round(time.time() - started, 1),
    }

    print("\n=== unprotected (clean images) ===")
    print(f"{'model':24s} {'acc':>7s}")
    for row in summary["clean"]:
        print(f"{row['model']:24s} {row['acc_paper']:7.3f}")

    print("\n=== protected by PMT ===")
    print(f"{'model':24s} {'acc(paper)':>11s} {'acc(pairwise)':>14s} {'mean cos_self':>14s}")
    for row in summary["protected"]:
        print(f"{row['model']:24s} {row['acc_paper']:11.3f} {row['acc_pairwise']:14.3f} "
              f"{row['cos_self_mean']:14.3f}")
    print(f"\nprivacy: PSNR={summary['psnr_mean']:.2f} dB   SSIM={summary['ssim_mean']:.3f}")

    tag = f"{args.dataset}_{'-'.join(args.auth_model)}"
    out_dir = os.path.join(args.out, tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S") + ".json")
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[eval] summary written to {out_path}")
    return summary


if __name__ == "__main__":
    main()
