# Roadmap

This repository is an MVP: the transformation and its headline evaluation are here, the rest of
the paper's experiments are still in the research code. Rough order of porting:

## Next

- **Reconstruction attack (Table 6).** Needs the RecFace reconstruction network trained on the
  authorised model's features (`train_recnet.py` in the research code) plus the SSIM / PSNR /
  COS / SRRA reporting. The published checkpoints were never released, so this has to include a
  training script, not just an evaluation script.
- **Robustness curves (Figs. 4–5).** `UP(σ, κ)` over noise bounds and kernel lengths: apply
  Gaussian noise / blur / affine / JPEG to the protected image before matching, and report the
  joint utility-privacy surface (LPIPS for privacy).
- **Attribute-estimation attack (Table 8).** Requires DeepFace (age/gender/race/emotion). It is
  a heavy, optional dependency, so it belongs behind an extra like
  `pip install pmt-face[attacks]`.

## Later

- Scalability sweep over all 2^5 − 1 subsets of authorised models (the paper's §6.8), which
  needs the remaining model checkpoints wired into the registry.
- Feature-side upload path (protecting embeddings instead of images, §5.2) — the transformation
  is the same, the input domain is not.
- A `PMT` variant that accepts a *shallow* encoder (first `k` layers) so the "user only holds a
  shallow model" claim of the paper is directly runnable, instead of relying on `--layers`
  intermediate-feature aggregation.
- Tests: a small synthetic-image unit test for the L∞ budget, the monotonic decrease of the
  feature distance, and the augmentation shapes.

## Known deviations from the paper

- The paper's Algorithm 1 writes `x̃ ← x̃ + α ∇J`, while the text (and Eq. 7, and this code)
  *minimises* the feature distance. The code follows Eq. 7.
- The released research runs hard-coded `use_IL=False`, so "layer aggregation: yes" in Table 4
  was not reproducible from them. Here layer aggregation is exposed as `--layers` and is off by
  default; re-checking Table 4 is on the list above.
