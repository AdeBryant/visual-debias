# Fixed-RGB RoPE origin and aligned real-image differences — 2026-12-25

## Protocol

Pinned DINOv3-S/16, same 768 normalized RGB preprocessing and weights as SPair dev. Use first source photo in each of 18 development categories; sorted alternating categories give nine calibration and nine evaluation photos (disjoint by category and image). **No sealed independent validation or official test access.** No matching labels, accuracy-based rank/strength selection, upstream code edits, or model training. All empirical bases rank 20.

1. Fixed-image intervention: in eval mode temporarily compose native patch RoPE sine/cosine output with a constant x-axis phase corresponding to +/-4 tokens (normalized x offset +/-8/48). Leave pixels, crop, padding, model weights, prefix tokens, and relative patch coordinates unchanged. Hook removed in finally; zero-offset and repeated native outputs match. This probes origin relative to unrotated class/storage prefixes, not border-derived position or all spatial information.
2. Whole-patch translation: +/-64 px horizontal, zero padded, exact pixel equality verified for all 1,444 common interior patch correspondences per photo/offset. The image context still changes. Wrong-correspondence control: take the shifted target at true offset PLUS a same-sign vertical 4-token offset **before** differencing (rather than permuting completed difference rows). Wrong matches retain exactly identical pixel patches in 0.058% of evaluation cases; this is a content-difference control, not a perfectly matched spatial null.
3. On calibration images, compute rank-20 eigenvectors of uncentered second moments of unit-feature differences separately for aligned translations, wrong pairs, and fixed-image origin offsets. Compare to centered blank SVD and original seeded random rank20. On distinct evaluation images, quantify fraction of difference energy captured by each basis, mean removed feature energy, and squared drift after normalized full projection. 18 conditions x 1,444 = 25,992 feature pair observations per condition type, correlated within nine photos. All aggregates are image-offset means.

## Mechanism validation

Pinned [RoPE source](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/layers/rope_position_encoding.py) and [attention](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/layers/attention.py) implement separate axes and unrotated prefixes. With identical pre-attention Q/K, a common orthogonal rotation cancels algebraically in patch/patch logits. On two photos and both signed offsets the computed first-block patch/patch relative RMS discrepancy was 1.31–1.34e-7; patch/patch argmax within that slice did not change. Prefix/prefix unchanged exactly; prefix/patch and patch/prefix relative logit discrepancies about 0.9–0.94%. **Absolute** patch/patch max discrepancy 1.125–1.25 despite small relative error (native RMS 0.96–1.12e6). Independent CPU checkpoint check confirmed unusually large first-block Q/K (zero normalized input Q max 1939.8, K max 700.6), with strict weight match; no claim actual softmax values are identical. Need numerical robustness guard before a causal claim. No claim that later block patch/patch interactions remain invariant.

The [How Vision Transformers Represent Position preprint, Appendix E.2](https://arxiv.org/html/2610.13992v1#A5.SS2) already demonstrates DINOv3-B prefix attention effects and border anchoring. [DVT ECCV24](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf) uses aligned-view denoising. Neither prefix nor aligned-view analysis itself is novel.

## Results on different development photos

Capture, standardized by energy in each perturbation type, and mean squared normalized-feature drift after projection (smaller is not always better: wrong correspondences should remain distinct).

| Rank-20 basis | Aligned shift capture (%) | Aligned drift | Origin capture (%) | Origin drift | Wrong-pair capture (%) | Wrong-pair drift | Feature energy removed, aligned (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| No projection | 0 | .020301 | 0 | .001377 | 0 | .418455 | 0 |
| Blank | 34.81 | .016235 | 21.01 | .001279 | 16.22 | .406948 | 14.74 |
| Random | 5.47 | .020331 | 5.50 | .001375 | 5.11 | .419216 | 5.27 |
| Aligned | 62.56 | .008010 | 28.51 | .001104 | 11.23 | .415030 | 10.69 |
| Wrong | 19.70 | .020908 | 14.93 | .001466 | 33.72 | .346935 | 20.25 |
| Origin | 41.38 | .013440 | 35.01 | .001018 | 12.69 | .411430 | 11.15 |

Aligned basis suppresses aligned shift drift by ~60.5% and fixed-image origin drift by ~19.8%, capturing more shift differences than blank while removing *less* ordinary feature energy on these photos. Wrong basis shrinks wrong-pair differences and fails to reduce either nuisance. Origin basis reduces origin drift ~26.0% but raw origin drift is only ~6.8% of raw aligned translation drift, so prefix-relative origin alone does not explain image-shift sensitivity. These are descriptive, matched-rank but **not energy-matched** feature-difference results. Wrong correspondences and aligned shifts differ greatly in magnitude and content. Differences in texture, boundary/global context, and numerical behavior remain. No independent correspondence or geometry benefit demonstrated, no novelty or production success claim.

Run output SHA256 `74a860b6942e5224ffa3dbb7bb81f645653185edf3cd2c8e46f6b23858bd4f0a`.

## Next gate

- Freeze aligned and origin rank-20 empirical candidates from these nine calibration photos; **do not tune** on other-category labels. Test on the 108 development pairs from the nine other categories (no calibration photos), matched raw/blank/random/wrong, mean-energy-matched partial arms using calibration only. Report same-category paired metrics, all queries including harms, grid and Gaussian readouts, resource cost; no independent holdout until candidate frozen.
- Check mechanism numerical robustness by holding first-block patch-patch logits exact (small test only, explicit attention reference), or evaluating common rotation in higher precision. Do not alter upstream files. Treat prefix-relative result as descriptive until validated.
- Test nontrivial geometry transforms and oracle-normalized metrics from previous protocol. Consider adding dual-axis calibration **only after** the existing horizontal candidate is tested; do not inflate experiment count to tune a favorable result.
