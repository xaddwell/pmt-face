"""Lightweight pair datasets for the four evaluation benchmarks.

The research code that produced the paper loaded every image straight onto a
GPU inside ``Dataset.__getitem__``, which breaks ``num_workers > 0`` and makes
CPU-only usage impossible.  Here images are read on the CPU as
``float32`` tensors in ``[0, 255]`` and moved to the device by the caller.

Expected layout (override anything with ``--images_dir`` / ``--pair_file``)::

    <data_root>/
      lfw/      lfw-112x112/<person>/<person>_0001.jpg
                lfw_pair.txt
      agedb30/  agedb30-112x112/00001.jpg ...
                agedb30_pair.txt
      calfw/    calfw-112x112/<person>/<person>_0001.jpg
      cfp/      cfp-112x112/001/frontal/01.jpg ...
                Protocol/{Pair_list_F.txt,Split/FF/*/{same,diff}.txt}

See ``docs/prepare_data.md``.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from imageio.v2 import imread
from torch.utils.data import Dataset

DATASETS = ("lfw", "agedb30", "calfw", "cfp")


def read_image(path: str) -> torch.Tensor:
    """Read an image as a ``(3, H, W)`` float32 tensor in ``[0, 255]``."""
    img = imread(path).astype(np.float32)
    if img.ndim == 2:  # grayscale
        img = np.repeat(img[..., None], 3, axis=2)
    return torch.from_numpy(np.ascontiguousarray(img.transpose((2, 0, 1))))


@dataclass
class Pairs:
    samples: list
    image_dir: str
    name: str

    def __len__(self):
        return len(self.samples)

    def stats(self) -> dict:
        labels = [s[2] for s in self.samples]
        return {"n_pairs": len(self.samples), "n_same": int(sum(labels)), "n_diff": int(len(labels) - sum(labels))}


class PairDataset(Dataset):
    def __init__(self, pairs: Pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        left, right, label = self.pairs.samples[index]
        return read_image(left), read_image(right), torch.tensor(int(label))


# --------------------------------------------------------------------- LFW
def _lfw_pairs(image_dir: str, pair_file: str, num_pairs: int | None, seed: int):
    suffix = ".jpg"
    samples = []
    with open(pair_file, encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split("\t")
            if len(fields) not in (3, 4):
                continue  # header "10 300" and blank lines
            name = fields[0]
            first = os.path.join(image_dir, name, f"{name}_{int(fields[1]):04d}{suffix}")
            if not os.path.exists(first):
                continue
            if len(fields) == 3:  # same identity
                second = os.path.join(image_dir, name, f"{name}_{int(fields[2]):04d}{suffix}")
                if not os.path.exists(second):
                    continue
                samples.append((first, second, 1))
            else:  # different identities
                other = fields[2]
                second = os.path.join(image_dir, other, f"{other}_{int(fields[3]):04d}{suffix}")
                if not os.path.exists(second):
                    continue
                samples.append((first, second, 0))
    return samples


# ----------------------------------------------------------------- AgeDB-30
def _agedb_pairs(image_dir: str, pair_file: str, num_pairs: int | None, seed: int):
    samples = []
    with open(pair_file, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 3:
                continue
            first = os.path.join(image_dir, fields[0])
            second = os.path.join(image_dir, fields[1])
            if os.path.exists(first) and os.path.exists(second):
                # AgeDB-30 labels are -1 / +1; map them onto 0 / 1
                samples.append((first, second, (int(fields[2]) + 1) // 2))
    return samples


# ------------------------------------------------------------------- CALFW
def _calfw_pairs(image_dir: str, pair_file: str, num_pairs: int | None, seed: int):
    """CALFW ships identities only, so pairs are sampled deterministically."""
    total = int(num_pairs or 6000)
    rng = random.Random(seed)
    people = sorted(d for d in os.listdir(image_dir) if os.path.isdir(os.path.join(image_dir, d)))
    if not people:
        return []

    half = total // 2
    samples = []
    for _ in range(half):  # same identity
        person = rng.choice(people)
        files = sorted(os.listdir(os.path.join(image_dir, person)))
        if len(files) >= 2:
            a, b = rng.sample(files, 2)
        else:
            a = b = files[0]
        samples.append((os.path.join(image_dir, person, a), os.path.join(image_dir, person, b), 1))

    for _ in range(total - half):  # different identities
        p1, p2 = rng.sample(people, 2)
        f1 = sorted(os.listdir(os.path.join(image_dir, p1)))
        f2 = sorted(os.listdir(os.path.join(image_dir, p2)))
        samples.append((os.path.join(image_dir, p1, rng.choice(f1)), os.path.join(image_dir, p2, rng.choice(f2)), 0))

    rng.shuffle(samples)
    return samples


# --------------------------------------------------------------------- CFP
def _cfp_pairs(image_dir: str, protocol_dir: str, num_pairs: int | None, seed: int):
    listing = os.path.join(protocol_dir, "Protocol", "Pair_list_F.txt")
    if not os.path.exists(listing):
        raise FileNotFoundError(f"CFP protocol file not found: {listing}")

    paths = {}
    with open(listing, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) == 2:
                paths[fields[0]] = fields[1].replace("../Data/Images", image_dir)

    split_dir = os.path.join(protocol_dir, "Protocol", "Split", "FF")
    same, diff = [], []
    for subset in sorted(os.listdir(split_dir)):
        for target, bucket in (("diff.txt", diff), ("same.txt", same)):
            path = os.path.join(split_dir, subset, target)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as handle:
                    bucket.extend(line.strip() for line in handle if line.strip())

    samples = []
    for index, line in enumerate(diff):
        a, b = line.split(",")[:2]
        samples.append((paths[str(int(a))], paths[str(int(b))], 0))
        if index < len(same):
            a, b = same[index].split(",")[:2]
            samples.append((paths[str(int(a))], paths[str(int(b))], 1))

    return [s for s in samples if os.path.exists(s[0]) and os.path.exists(s[1])]


# ------------------------------------------------------------------ factory
def default_image_dir(name: str, data_root: str) -> str:
    return os.path.join(data_root, name, f"{name}-112x112")


def default_pair_file(name: str, data_root: str) -> str:
    candidates = {
        "lfw": [os.path.join(data_root, "lfw", "lfw_pair.txt")],
        "agedb30": [os.path.join(data_root, "agedb30", "agedb30_pair.txt")],
    }.get(name, [])
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"no pair list found for {name!r}; pass --pair_file "
        f"(expected one of {candidates or ['n/a']})"
    )


def build_pairs(
    dataset: str,
    data_root: str,
    images_dir: str | None = None,
    pair_file: str | None = None,
    num_pairs: int | None = None,
    seed: int = 0,
) -> Pairs:
    """Build the pair list for ``dataset`` (``lfw``/``agedb30``/``calfw``/``cfp``)."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")

    images_dir = images_dir or default_image_dir(dataset, data_root)
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(
            f"image directory not found: {images_dir}\n"
            f"  pass --data_root / --images_dir, see docs/prepare_data.md"
        )

    if dataset in ("lfw", "agedb30"):
        pair_file = pair_file or default_pair_file(dataset, data_root)
        builder = _lfw_pairs if dataset == "lfw" else _agedb_pairs
        samples = builder(images_dir, pair_file, num_pairs, seed)
    elif dataset == "calfw":
        samples = _calfw_pairs(images_dir, pair_file, num_pairs, seed)
    else:  # cfp needs the protocol directory next to the images
        protocol_dir = pair_file or os.path.dirname(os.path.normpath(images_dir))
        samples = _cfp_pairs(images_dir, protocol_dir, num_pairs, seed)

    if not samples:
        raise RuntimeError(f"no usable pairs found for {dataset!r} under {images_dir}")

    random.Random(seed).shuffle(samples)  # deterministic subset, both classes present
    if num_pairs is not None:
        samples = samples[: int(num_pairs)]
    return Pairs(samples=samples, image_dir=images_dir, name=dataset)
