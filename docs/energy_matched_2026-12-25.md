# Energy-matched projection controls — 2026-12-25

Locked 216 development SPair validation pairs, 250 distinct images, 1566 queries; unchanged frozen DINOv3-S/16, stride 16, 768px input, same grid candidates and Gaussian readout as the previous decomposition. No independent holdout or official test access.

## Design

The previous same-rank random control removes only 5.6852% mean squared feature energy, while fixed blank rank 20 removes 18.0358%. To disentangle mean deletion budget from direction, use two additional **pre-specified, label-independent** controls:
- Nested random rank 69: round(384 × previous blank mean energy). Preserve original random rank-20 span by extending its Gaussian matrix before QR; confirm projector equality.
- Partial blank attenuation \(x' = x - s UU^T x\), then unit-normalize, where \(s=1-\sqrt{1-E_{random20}/E_{blank}}=0.1724838626\). Squared energy removed before normalization is \((2s-s^2)||U^Tx||^2\). This is not an orthogonal projection. Mean match is exact; tokenwise energy distributions need not agree.

All arms use cosine scores and identical candidate sets/readouts; no labels choose ranks or attenuation. Check raw/full/random20 pair mean reproduces earlier records before saving.

## Results

| Arm | Mean energy removed (%) | Grid Top-1 pair (%) | Grid Top-1 micro (%) | Grid Top-5 pair (%) | Gaussian Top-1 pair (%) | Mean grid error (px) |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0 | 47.12 | 53.51 | 59.87 | 47.37 | 83.14 |
| Blank full rank 20 | 18.0358 | 49.14 | 52.17 | 65.59 | 48.82 | 68.57 |
| Random rank 20 | 5.6852 | 46.20 | 52.81 | 59.92 | 46.35 | 84.41 |
| Random rank 69 | 17.8578 | 46.12 | 52.68 | 59.09 | 46.46 | 83.73 |
| Blank partial rank 20 | 5.6852 | 47.44 | 53.51 | 60.44 | 47.43 | 79.07 |

Pair means average across pairs, micro across queries. Full blank beats approximate-energy-matched random by 3.01 pair-mean percentage points, but loses 0.51 micro points. Partial blank beats equal-rank/equal-mean-energy random by 1.24 pair points and 0.70 micro points; compared with raw, gains +0.32 pair points, micro unchanged (838/1566), error improves 4.07 pixels. Full blank still trades query micro for pair-average/error gains. This is evidence for direction-specific behavior relative to **one fixed random draw**, not proof that deleted content represents position, not a new achieving method, no statistical generalization claim. Rank-69 differs in rank, same-energy partial blank differs in operation; energy distribution also differs. No success declaration.

Executed real GPU run, output SHA256 `2c7cafe49c1fdea3b5872b8c35d3ebd990c5d88ce54a14dda8cfb1611a0b392f`; 10 existing tests pass. Previous decomposition SHA256 `65f2ee53c6b4db3e079f890d4e17592d7f196feb6294a883814dc92677893c3e`.

## Next gate: position nuisance vs useful geometry

1. Do not tune attenuation against these labels or open sealed holdout. Obtain a direct, label-independent basis candidate from aligned real-photo feature differences under known whole-patch shifts: compare covariance of aligned differences and within-view feature variation; separate calibration photos from evaluation photos. Compare with blank/random/sham alignment and energy controls. Align literal pixels, keep common interior, and distinguish the intervention's context change from position itself. [DVT ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf) already uses aligned multi-view features and learned denoising; this is a falsification/diagnostic, not a novelty claim.
2. For geometry preservation use a nontrivial planar transform on development photos to verify implementation; then, if accessible, author-linked [HPatches full sequences](https://github.com/hpatches/hpatches-dataset#full-image-sequences), not the 4.2GB patch bundle. A bounded 64 KiB suffix request from the GPU server timed out (no verified range support, no full download). Try a limited alternative route to two preselected sequences, but do not stall research on transfer. Do not claim synthetic transforms are external HPatches validation.
3. Use actual preprocessing coordinate convention (integer pixel centers with half-pixel resize; stride-16 first center 7.5); derive \(H_{grid}=A_t H A_s^{-1}\), check with synthetic points, use homography only for scoring/visibility, never restrict matcher to true-near candidates. For each fixed valid query report closest eligible center error \(e_{min}\), reachable fraction at thresholds 3/8/16 px, conditional hit rate on that common subset, and median/P90 excess error \(e_{pred}-e_{min}\). Interior grid quantization alone can cause up to 11.31 px error; a uniform-phase 3px reachability of about 11% is illustrative, not a dataset estimate. Report both absolute and oracle-adjusted error, per-image/pair or sequence macro, separate illumination/viewpoint; no standard HPatches leaderboard claim. Continuous readout, if used, is a separate comparison.
4. Future independent evaluation only after freezing one candidate, including semantic and geometry guardrails. If directional specificity does not produce a credible mechanism, pivot to validated calibration/engineering rather than claim improvement by selecting favorable averages.
