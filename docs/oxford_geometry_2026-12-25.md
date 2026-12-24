# Frozen Oxford real-view geometry smoke check — 2026-12-25

## Data and fixed design

The previous synthetic contrast-matched result was small but improved mean error in all six transform/texture groups. Falsify it on the two **preselected**, public Oxford VGG [Affine Covariant Features](https://www.robots.ox.ac.uk/~vgg/research/affine/) real-image sequences described in prior gate: bark (scale/rotation), graf (viewpoint). Author-hosted archives redirected to `https://thor.robots.ox.ac.uk/affine/bark.tar.gz` (5,941,281 bytes, SHA256 `f631c09a0f43fc1e092203f32f8f27e2e43e59b524918255d45474c50c91ea4f`) and `graf.tar.gz` (8,414,417 bytes, SHA256 `999871b945ee968a00a0d5f9af957d1382fb9dae1511cdee9553366817b53b5b`). Exact sizes checked against HTTPS Content-Length; Python opens only the eleven expected regular members per archive (6 PPM, 5 homography strings); no filesystem extraction, no media uploaded. Original dataset license/redistribution not assumed. [OpenCV tutorial](https://docs.opencv.org/3.4.20/db/d70/tutorial_akaze_matching.html) uses Oxford graf 1→3, same view/homography, not an independent additional dataset.

Reproduce all frozen strengths from the separate SPair calibration photos: prior contrast rank20 and s=.3705896, no Oxford fitting or tuning. All five pairs per sequence, source image 1 vs 2..6; no rejection. Identical direct resize 768 square, 16 stride, full target lattice for all methods. Ground truth visibility/truth only. Conjugate author original-coordinate H by resize maps; for graf 1→3 original size 800×640, resized source center (383.5,383.5) maps to (368.12558948,403.00096417) exactly matching preflight. Low/high texture quartiles and fixed 64 each in common visible interior, sampled anew by fixed RNG per pair. 1280 conditions in 10 pairs; only **two** scenes, source images recur. Pair macro per sequence, same candidate/queries/readout; no standard Oxford detector-descriptor benchmark leaderboard claim.

## Results

Measured oracle 3/8/16-px reachability bark 10.16/77.81/100%, graf 11.41/77.81/100%. P90 is mean of per-pair P90 excess, not pooled tail. Scene macros:

| Method | Bark grid hit16 (%) | Bark mean err (px) | Bark P90 excess | Graf hit16 (%) | Graf mean err (px) | Graf P90 excess |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 5.78 | 254.91 | 456.49 | 51.09 | 40.11 | 92.42 |
| Blank full | 11.56 | 203.02 | 409.36 | 54.06 | 41.83 | 90.13 |
| Random full/matched | 5.94 | 254.27 | 457.18 | 50.00 | 40.70 | 93.21 |
| Aligned full | 9.22 | 220.89 | 438.48 | 53.28 | 33.23 | 63.02 |
| Wrong full | 5.78 | 251.33 | 452.62 | 48.12 | 46.47 | 119.14 |
| Origin full | 7.19 | 236.79 | 462.31 | 53.59 | 34.14 | 70.91 |
| Contrast full | 9.84 | 221.24 | 437.98 | 54.84 | 31.59 | 56.26 |
| Blank matched | 5.94 | 245.20 | 454.93 | 51.09 | 39.62 | 92.95 |
| Aligned matched | 7.19 | 241.06 | 452.72 | 51.56 | 37.53 | 83.18 |
| Wrong matched | 5.78 | 254.00 | 457.17 | 49.84 | 41.55 | 97.31 |
| Origin matched | 6.41 | 247.13 | 456.81 | 51.56 | 38.06 | 89.56 |
| Contrast matched | 7.19 | 238.94 | 450.13 | 53.91 | 34.66 | 72.71 |

Frozen contrast matched vs raw bark +1.41 pp hit16, -15.97px mean; graf +2.81 pp, -5.45px mean and -19.71px P90. Mean error decreases on every one of ten pairs; bark 1→3/1→4 hit unchanged, all other paired hits rise. Graf full has +3.75pp and -8.52px mean vs raw; versus blank +.78pp and -10.24px mean. On bark blank full substantially better than contrast full (11.56 vs 9.84% hits, 203.02 vs 221.24 pixels mean). At matched strength blank and contrast remove same calibration average budget, not measured Oxford energy. Contrast matched outperforms other matched arms on graf, but bark absolute hit is unacceptable. Gaussian hit16 raw/blank full/contrast matched: bark 5.94/11.25/7.50%; graf 52.34/55.31/55.16%. No robust generalization claim, two scenes only, no comparison to full multiview matchers. No semantic improvement on previous gate; still not suitable as universal debiasing.

The external result establishes a specific, small geometry signal worth retaining as a frozen component, not enough to satisfy project goal. Local aggregate SHA256 `4cf5cc77913a0eb1b089f25bb2e2b4c153d4396293cdaf75cc8c4419286b9ced`; wall time 7.15s including calibration/model/encoding/scoring, no comparative latency claim.

## Next step

No more subspace sweeps; preserve these fixed contrast and aligned directions. On semantic and geometry, test **specific intervention-based reliability**, fixed accepted coverage, stronger raw max/margin and forward/backward consistency baselines and equal-compute view-based score. Predeclare risk/coverage and failure criteria before scoring; a little geometry gain alone is insufficient. For a planar registration product check traditional geometric matching/RANSAC and stronger learned correspondence baseline under their native successful registration task separately (not pretending sparse SIFT and dense patch-grid same output). A useful system should recognize non-matchable/hard cases rather than silently return a confident bad location. First seek evidence of predictive reliability beyond existing easy score signals, not a confidence wrapper. Keep SPair independent holdout sealed until a candidate that actually meets a predeclared evidence gate is frozen; no test tuning.
