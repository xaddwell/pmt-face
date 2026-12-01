# Preparing the evaluation data

The four benchmarks used in the paper are **not redistributed** with this
repository — every one of them has a research license that forbids it. Request
the images from the original authors, detect + align the faces with MTCNN, and
resize the crops to 112×112 (the models in `facebench/models` expect exactly
that). The cropped image is used as an RGB float tensor in `[0, 255]`; there is
no mean/scale normalisation at load time (each backbone does its own).

Below is the layout the code expects by default; every path can also be passed
explicitly with `--images_dir` / `--pair_file`.

## LFW

- Source: <http://vis-www.cs.umass.edu/lfw/> (6 000 verification pairs).
- Layout:

```
data/lfw/
  lfw_pair.txt            # official pair list, tab separated
  lfw-112x112/
    Aaron_Eckhart/Aaron_Eckhart_0001.jpg
    ...
```

`lfw_pair.txt` lines are either `name<TAB>idx1<TAB>idx2` (same identity) or
`name1<TAB>idx1<TAB>name2<TAB>idx2` (different identities), matching the
official `pairs.txt` order.

## AgeDB-30

- Source: <https://ibug.doc.ic.ac.uk/resources/agedb/>
- Layout:

```
data/agedb30/
  agedb30_pair.txt        # "00001.jpg 00002.jpg <label>", label ∈ {-1, +1}
  agedb30-112x112/
    00001.jpg
    ...
```

The loader maps `-1 → different`, `+1 → same`, exactly like the original code.

## CALFW

- Source: <http://whdeng.cn/CALFW/index.html>
- Layout: one directory per identity, the loader samples positive and negative
  pairs with a fixed seed (`--seed`), because CALFW ships identities, not pairs.

```
data/calfw/calfw-112x112/Aaron_Eckhart/Aaron_Eckhart_0001.jpg
```

## CFP-FF

- Source: <http://www.cfpw.io/>
- Layout: the images plus the official protocol files:

```
data/cfp/
  Protocol/
    Pair_list_F.txt
    Split/FF/<subset>/{same.txt,diff.txt}
  cfp-112x112/001/frontal/01.jpg
```

## Sanity check

```bash
python - <<'PY'
from facebench import build_pairs
for name in ["lfw", "agedb30", "calfw", "cfp"]:
    try:
        print(name, build_pairs(name, "data", num_pairs=20).stats())
    except Exception as exc:
        print(name, "MISSING:", exc)
PY
```

Roughly balanced `n_same` / `n_diff` means the pair list was parsed correctly.
