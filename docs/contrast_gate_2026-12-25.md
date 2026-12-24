# Trace-contrast nuisance direction: final plain-projection mechanism gate — 2026-12-25

## Design and reproducibility

One predeclared candidate after the frozen semantic and planar geometry gates. On identical nine calibration photographs and exact same known correspondences, construct rank-20 orthogonal eigenbasis of

```
Q = D_aligned.T @ D_aligned / trace(D_aligned.T @ D_aligned)
    - D_wrong.T @ D_wrong / trace(D_wrong.T @ D_wrong)
```

Use top 20 positive eigenvectors; condition met (20th eigenvalue .0036353). Equal trace mass rather than fitting a weight; wrong-correspondence control is content variation proxy, not true semantic covariance. This is a contrastive-PCA-style control ([Abid et al., Nature Communications 2018](https://www.nature.com/articles/s41467-018-04608-8)), **not a novelty claim**. Same original common calibration deletion budget 6.0340%; contrast full native-calibration energy 9.9927%, matched strength .3705896. In evaluation native energy 9.8926%, matched 5.9736%. Old five controls frozen; no coefficient or rank sweep. Semantic readout and geometry synth preprocessing identical to prior commits. The previously reported control summaries reproduced **exactly** in both runs. No sealed SPair holdout, official test or external real-view data accessed.

## Results

108 other-category development pairs, 127 images, 778 keypoints:

| Method | Pair Top-1 (%) | Micro Top-1 (%) | Pair Top-5 (%) | Gaussian pair (%) | Gaussian micro (%) | Mean error (px) | Fix / harm vs raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw | 47.85 | 54.24 | 61.27 | 48.38 | 54.76 | 83.46 | 0/0 |
| Blank full | 49.91 | 51.29 | 66.94 | 49.57 | 51.03 | 68.73 | 52/75 |
| Aligned full | 49.74 | 52.96 | 64.85 | 48.75 | 52.44 | 76.10 | 36/46 |
| Contrast full | 48.26 | 52.06 | 64.63 | 47.22 | 51.41 | 77.53 | 31/48 |
| Blank matched | 48.40 | 54.50 | 61.49 | 48.23 | 54.50 | 81.35 | 17/15 |
| Aligned matched | 48.45 | 53.98 | 61.63 | 48.00 | 53.60 | 80.54 | 18/20 |
| Contrast matched | 48.00 | 53.60 | 61.61 | 47.91 | 53.73 | 80.18 | 17/22 |

Contrast full vs raw +0.41 pair pp, -2.19 micro pp; matched +0.15/-0.64. Both micro negative under every photo or category deletion. Full vs raw photo-deletion pair range -1.02…+.81 pp (5 sign reversals), micro -2.59…-1.73 pp (0); matched pair -.32…+.51 (12), micro -.92…-.39 (0). No semantic path improvement.

Nine other-category photos x 3 fixed planar transformations x 128 queries = 3,456 dependent conditions:

| Method | Mean grid error | Median excess | P90 excess | Cond. hit3 (%) | Cond. hit8 (%) | Hit16 (%) | Gaussian mean error | Gaussian hit16 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 14.78 | 1.73 | 26.86 | 66.93 | 48.87 | 70.31 | 14.60 | 72.37 |
| Blank full | 17.44 | 1.68 | 29.20 | 69.77 | 49.34 | 70.25 | 17.46 | 71.47 |
| Aligned full | 14.51 | 1.34 | 24.60 | 71.32 | 50.22 | 71.93 | 14.44 | 72.86 |
| Contrast full | 14.37 | 1.14 | 24.12 | 71.06 | 50.40 | 72.37 | 14.27 | 73.23 |
| Blank matched | 14.71 | 1.60 | 26.96 | 67.96 | 49.34 | 70.43 | 14.60 | 72.22 |
| Aligned matched | 14.40 | 1.44 | 25.32 | 67.96 | 49.78 | 71.09 | 14.30 | 72.71 |
| Contrast matched | 14.19 | 1.39 | 24.31 | 67.96 | 49.93 | 71.73 | 14.07 | 73.38 |

Contrast matched mean error -0.59px vs raw and +1.42 pp hit16; P90 excess improves 2.55px. Every transform/texture mean error slightly better than raw (rotation low/high 16.23/16.30 vs 16.85/16.45; affine 12.58/13.37 vs 13.70/14.63; perspective 13.13/13.55 vs 13.15/13.92). Full rotation still worsens. Same-coordinate incorrect count 40 raw and matched; full 39. Small geometry-specific effect, not a general-purpose method. No external-view gain demonstrated. The contrast mechanism does not rescue semantics, so stop tuning universal deletion strengths/bases on this cohort.

15 core tests pass (including contrast direction and scale invariance, reject no positive directions, geometry). Output hashes:
- Matching `9052ac05d87e12fe0d7d3302b3d5c0dfbfca65a4105b8411585d3c5eb045f46a`.
- Geometry `66077e5491b1d0a40ae644f75c1b9b4f29fd589c9ccc39134e1aeaa45600cb59`.
- Existing control summary exact equality to prior JSONs in both, independent holdout remains sealed.

## Stop/pivot decision

- **Universal rank-20 subspace deletion path fails the joint semantic/geometry improvement criterion.** Do not open SPair holdout just to rescue weak performance. A small geometry-only fixed contrast-matched candidate could be independently falsified on real views if small suitable data are available. We identified the [Oxford VGG Affine Covariant Features test data](https://www.robots.ox.ac.uk/~vgg/research/affine/) (official separate PPM/homography bundles, [links indexed by CVSSP](https://cvssp.org/featurespace/web/related_papers/graffiti.html)); use preselected bark (zoom/rotation) and graf (viewpoint), pairs 1-to-2 through 1-to-6, no tuning and no target-label access for matching. Verify archive availability, safe extraction and coordinate convention before use; do not redistribute images. This is distinct from standard detector/descriptor evaluation. If blocked, no further large download.
- Shift primary research emphasis to **reliability of spatial/semantic matching under controlled nuisance intervention**, not arbitrary subspace deletion or prompt tools. Falsifiable next hypothesis: an explicitly nuisance-induced score/ranking instability signal at fixed query/target candidates predicts matching failure *beyond* max cosine, top1–top2 margin, reverse consistency, and generic view augmentation at matched compute. Test selective risk vs coverage with equal accepted counts and fixed scores, cross-task semantic and geometry, calibration separate from decision; establish benefit at same coverage without claiming abstention improves raw accuracy. If naive disagreement merely duplicates margin, abandon it promptly. Search recent selective matching/uncertainty and view-consistency prior art before positing novel method.
- Long-term project remains active: negative result on this path is not proof that a viable match-reliability method or useful library is impossible. Keep full results; no success or award claim.
