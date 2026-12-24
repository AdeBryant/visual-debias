# Frozen aligned/origin bases: non-calibration-category matching — 2026-12-25

## Locked protocol

Regenerate exactly the calibration moments from the previous nine development photos using their fixed horizontal ±4-token transformations and original weights; trace matches prior result. Freeze ranks (20) and strengths before scoring the 108 development pairs from the nine **other** categories: 127 category-qualified distinct images, 778 query keypoints. No sealed independent holdout or SPair test accessed. Same raw, blank, random, aligned, wrong, and origin bases; same candidate lattice, grid top-1/top-5, and Gaussian readout. Query source keypoints are provided; target keypoints and target box solely for scoring.

Set common deletion budget to minimum mean normalized-feature squared energy across all bases on nine native **calibration** photos: 6.0340%. For each basis use strength s=1-sqrt(1-budget/E_cal), no tuning. Full projection (s=1) also evaluated as predeclared. Test removal energies can differ because calibrated only on other photos.

| Basis | Full energy in eval (%) | Matched strength | Matched energy in eval (%) |
|---|---:|---:|---:|
| Blank | 17.4873 | .170138 | 5.4443 |
| Random | 5.5627 | 1 | 5.5627 |
| Aligned | 11.8882 | .277475 | 5.6820 |
| Wrong | 20.3894 | .117988 | 4.5276 |
| Origin | 12.5723 | .256378 | 5.6201 |

Score by exact dot decomposition for normalized partially projected features; no raw weights or feature cache persisted. FoRIS-style control: the [authors' public segmentation gate](https://github.com/Xi-Mu-Yu/FoRIS/blob/main/models/foris.py#L265-L306) uses foreground-mask mean vs target global mean of unit tokens and cosine threshold .80. Here the mean of supplied source keypoint tokens substitutes for source mask; target global mean only. This is a query-input-only approximation, not a reproduction of [FoRIS Appendix C](https://arxiv.org/html/2609.03384v1#A3). Gate triggered 107/108 pairs (99.07%), with same hit metrics as fixed blank. Do not count as a strong separate adaptive outcome; no threshold sweep.

## Results

| Arm | Grid Top-1 pair (%) | Grid Top-1 micro (%) | Grid Top-5 pair (%) | Gaussian pair (%) | Gaussian micro (%) | Mean grid error (px) | Fix / harm vs raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 47.85 | 54.24 | 61.27 | 48.38 | 54.76 | 83.46 | 0 / 0 |
| Blank full | 49.91 | 51.29 | 66.94 | 49.57 | 51.03 | 68.73 | 52 / 75 |
| Random full/matched | 47.04 | 53.73 | 61.36 | 47.42 | 53.98 | 84.45 | 8 / 12 |
| Aligned full | 49.74 | 52.96 | 64.85 | 48.75 | 52.44 | 76.10 | 36 / 46 |
| Wrong full | 45.53 | 53.21 | 59.21 | 46.18 | 53.60 | 86.92 | 37 / 45 |
| Origin full | 47.50 | 52.57 | 62.35 | 46.74 | 52.19 | 80.10 | 29 / 42 |
| Blank matched | 48.40 | 54.50 | 61.49 | 48.23 | 54.50 | 81.35 | 17 / 15 |
| Aligned matched | 48.45 | 53.98 | 61.63 | 48.00 | 53.60 | 80.54 | 18 / 20 |
| Wrong matched | 47.40 | 54.24 | 61.87 | 47.66 | 54.24 | 85.10 | 8 / 8 |
| Origin matched | 48.20 | 54.76 | 61.40 | 47.82 | 54.50 | 82.97 | 18 / 14 |
| FoRIS-style | 49.91 | 51.29 | 66.94 | 49.57 | 51.03 | 68.77 | 52 / 75 |

Aligned full vs raw +1.89 pp pair, -1.29 pp micro; vs blank full -0.18 pp pair, +1.67 pp micro. Improves average error relative raw, but less than blank. Matched aligned nearly ties matched blank pair (+0.05 pp) and loses micro (-0.51 pp). Origin matched gains only 4 queries vs raw; pair +0.35 pp, Gaussian pair -0.56 pp. **Prior 60.5% reduction in aligned feature drift does not yield a robust semantic correspondence improvement.** No candidate meets semantic go-forward bar on these pair and point metrics.

## Shared-photo sensitivity

Pairs share images. Delete *all* pairs incident to each category-qualified photo, irrespective of role; recompute pair and micro differences. 127 photo groups, maximum 5 incident pairs; separately delete one of nine categories (12 pairs). Descriptive sensitivity only, not IID CIs. Report ranges and strict sign flips (zero not reversal).

| Contrast | Full pair / micro delta (pp) | Photo deletion pair range / flips | Photo deletion micro range / flips | Category deletion pair range / flips | Category deletion micro range / flips |
|---|---|---|---|---|---|
| Aligned full - raw | +1.89 / -1.29 | +.52…+2.33 / 0 | -1.69…-.53 / 0 | +.21…+3.14 / 0 | -1.92…+.66 / 1 |
| Aligned full - blank full | -.18 / +1.67 | -1.13…+.94 / 8 | +.14…+2.20 / 0 | -1.33…+1.54 / 2 | -.66…+2.56 / 1 |
| Aligned matched - raw | +.60 / -.26 | +.14…+.97 / 0 | -.52…0 / 0 | +.16…+.82 / 0 | -.43…-.14 / 0 |
| Origin matched - raw | +.35 / +.51 | -.12…+.71 / 3 | +.14…+.80 / 0 | -.13…+1.13 / 1 | -.16…+.96 / 1 |

Full local pair summaries and remaining contrasts saved. Locked sensitivity estimator for any eventual sealed cohort (244 pairs, 71 photos): same joint both-role photo deletion and separate category deletion, full deltas, ranges, sign reversals and maximum degree, not a confidence interval. Do not use test or holdout to optimize.

GPU run wall time from program entry 10.85 s (model, fitting, extraction and scoring combined; not comparative latency benchmark). Ten core tests passed. Local aggregate and pair-summary JSON SHA256 `bbb795f05b3b7b0a6d08585df8d2a041691e6339889b9225cbb115d31b7bf8cc`.

## Decision

No sealed holdout opening. Test oracle-normalized geometry under predeclared nontrivial planar transforms on the same non-calibration category development photos, with calibration/strength frozen and wrong/random controls; if useful, try a tiny external real-view sample, not an enormous dataset. The aligned basis may have utility for same-instance geometric robustness even without semantic transfer gain; judge against raw/blank with reachable set, excess error, absolute error and wrong-alignment controls. If no geometry benefit, abandon plain projection as primary product path, not the long-term aim. One principled alternative before pivot: constrain nuisance subspace against content variation estimated without labels on calibration photos (e.g. contrast aligned versus wrong-correspondence second moments, with rank, strength and feature-energy guardrails). Such a candidate must show distinct benefit without picking a favorable metric or tuning these evaluation labels. Consider a validated, multi-task reliability/calibration toolkit only if useful beyond reporting a failure and beyond generic prompts. No milestone or success claim.
