# Frozen subspace geometry preservation: controlled planar transforms — 2026-12-25

## Protocol

Nine non-calibration-category development photos (same nine as origin/shift probe), no sealed holdout, no official test. Recreate all five frozen rank-20 bases from the same nine distinct calibration photos, verify difference-moment traces and matched strengths against the earlier 108-pair gate. No accuracy or geometry-based strength selection. Evaluate raw, full and calibration-energy-matched projection on 3 fixed, nontrivial transforms:
- centered 15-degree rotation + (11,-9) pixel shift;
- affine matrix [[.83,.12,17],[-.08,1.07,-13],[0,0,1]] around center;
- centered mild perspective [[.96,.09,19],[-.06,.94,-15],[.00038,-.00028,1]].

All 768-square images from same preprocessing. Integer-pixel-center map, inverse homography sampled in torch grid_sample bilinear with align_corners=False, zero padding; rounding to uint8. Sanity checks: identity reconstructs RGB exactly, integer 32px translation matches the existing literal pixel translation, nontrivial forward/inverse point roundtrip, anisotropic resize conjugation unit tests. No claim external multiview data. Query truth = homography-applied source center; common valid interior and target-visible query set; 64 low-gradient and 64 high-gradient centers from within-image quartiles per photo/transform, fixed RNG. Candidates = **all 2,304 target lattice centers** for all methods, including padding; no ground-truth search window. 3,456 conditions, correlated within nine photos, equal counts per image/transform/texture. Gaussian readout separately evaluated.

New pure NumPy geometry helpers implement pixel-center resize, projective point forward, closest-center oracle, actual error, conditional reachability and excess error. For an external dataset with H in original integer-center coordinates use H_grid = A_target H A_source^-1. Threshold accuracy alone is misleading: measured 3px oracle reachability 11.20%, 8px 79.34%, 16px 100%; mean oracle 6.05 px. These are actual measurements for our sampled synthetic image conditions, not HPatches standard scores.

## Results

| Arm | Mean grid error (px) | Median excess (px) | P90 excess (px) | 3px hit given reachable (%) | 8px hit given reachable (%) | 16px hit (%) | Gaussian mean error (px) | Gaussian 16px hit (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 14.78 | 1.73 | 26.86 | 66.93 | 48.87 | 70.31 | 14.60 | 72.37 |
| Blank full | 17.44 | 1.68 | 29.20 | 69.77 | 49.34 | 70.25 | 17.46 | 71.47 |
| Random full/matched | 14.80 | 1.67 | 26.86 | 66.67 | 49.12 | 70.52 | 14.63 | 72.14 |
| Aligned full | 14.51 | 1.34 | 24.60 | 71.32 | 50.22 | 71.93 | 14.44 | 72.86 |
| Wrong full | 14.97 | 2.03 | 27.25 | 67.18 | 48.03 | 69.39 | 14.81 | 71.09 |
| Origin full | 14.66 | 1.38 | 26.73 | 69.77 | 50.00 | 70.63 | 14.59 | 72.05 |
| Blank matched | 14.71 | 1.60 | 26.96 | 67.96 | 49.34 | 70.43 | 14.60 | 72.22 |
| Aligned matched | 14.40 | 1.44 | 25.32 | 67.96 | 49.78 | 71.09 | 14.30 | 72.71 |
| Wrong matched | 14.75 | 1.74 | 26.92 | 67.18 | 48.94 | 70.34 | 14.59 | 72.31 |
| Origin matched | 14.56 | 1.60 | 26.57 | 68.22 | 49.42 | 70.40 | 14.43 | 72.51 |

Raw absolute 3px/8px hits 7.49/38.77%; aligned full 7.99/39.84%. Both use same reachable denominator; no comparative leaderboard claim. Strict same-coordinate wrong (>16px error) counts raw 40, aligned full 40, blank full 37; no shortcut reduction from that proxy.

Aligned full vs raw: +1.62 pp 16px hit, -0.27 px mean, -2.27 px P90 excess; vs blank full +1.68 pp, -2.93 mean. Aligned matched vs raw +0.78 pp hit and -0.38 px mean; still a minor effect. Look across transforms rather than selecting best:
| Transform/texture | Raw error / hit16% | Blank full | Aligned full | Aligned matched |
|---|---:|---:|---:|---:|
| Rotation low | 16.85 / 65.62 | 17.37 / 68.40 | 17.41 / 67.53 | 16.41 / 67.36 |
| Rotation high | 16.45 / 66.67 | 17.34 / 65.62 | 17.64 / 67.01 | 16.41 / 66.67 |
| Affine low | 13.70 / 74.83 | 14.09 / 73.61 | 12.10 / 76.91 | 13.00 / 75.17 |
| Affine high | 14.63 / 68.75 | 15.31 / 68.92 | 12.90 / 72.57 | 13.66 / 70.49 |
| Perspective low | 13.15 / 74.48 | 22.91 / 74.65 | 13.57 / 75.00 | 13.20 / 75.17 |
| Perspective high | 13.92 / 71.53 | 17.60 / 70.31 | 13.44 / 72.57 | 13.71 / 71.70 |

Full aligned gain concentrated in affine case; rotation mean error worsens. Blank full's low-texture perspective tail increases substantially despite nearly equal hit16. The most promising empirical direction is robust geometry rather than semantic-only shortcuts, but synthetic effect is small/heterogeneous; no established external gain or publishable claim. Prior semantic result had adverse micro and no clear blank comparison win. [Does Where Matter?](https://arxiv.org/html/2612.31437) directly studies task-dependent debiasing and geometry; PROPOSE uses controlled 3D scene labels, not our synthetic planar matching.

Tested real GPU + 13 core tests including 3 new geometry cases. Local aggregate SHA256 `db67429fb1dfac0318aca3e36e69ab5bd5b177217b102db069a6ba1c67ce197a`, full runtime 13.84 seconds including fitting and all scoring (not latency comparison). No images/features or test annotations copied to repo.

## Next decision

1. No holdout opening; plain full projection is not a satisfactory primary product based on both gates. One last predeclared mechanism check: covariance of known aligned perturbation differences contrasted with wrong-correspondence/content differences (trace-normalized or regularized whitening, explicitly constrained to prevent removing content). Fix rank and removal strength on calibration only. Include original align basis, blank, wrong, random, and raw. This is an established contrastive/subspace concept, not a novelty claim; objective is to see if it outperforms prior directions in both semantic point micro and geometry tail, not just reproduce lower drift.
2. If justified by evidence, evaluate a tiny external real-view pair subset (author-linked HPatches full images/homographies; GPU network suffix request timed out previously). Do not run a large download merely to rescue weak metrics. For any external route, verify permitted source and coordinate mapping first.
3. If constrained direction fails, pivot away from deleting a universal subspace toward an explicit reliability/ambiguity mechanism or a distinct reusable capability for frozen visual embeddings. Seek a concrete task and stronger comparison, not a generic confidence wrapper or another arbitrary strength sweep. Continue long-term task, no success/failure declaration yet.
