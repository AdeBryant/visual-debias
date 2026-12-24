# Fixed-candidate confidence-ordered robust fitting — 2026-12-25

Reproduce all 16 unranked proposal/fitter arms from the blind registration test, **every saved pair result exactly**. Add 17 ordered grid proposal arms: no geometry or candidate changes, only stable sort by one-map max or equal-rank max, separated margin, reverse rank (strong); for raw winner add blank, contrast or random anchor margin as fourth equal rank; for projected winner add raw anchor margin (including random control). Sort all 1444 predeclared source-only grid candidates (same target predictions) before standard [OpenCV PROSAC](https://docs.opencv.org/4.5.1/d1/df1/md__build_master-contrib_docs-lin64_opencv_doc_tutorials_calib3d_usac.html) sampling. Same MAGSAC score, threshold8, 5000 attempts, seeds 0/1/2, no target truth during fitting; scorer independent common-grid reference P90 as in prior. Unit test verifies exact reordering without change/omission. Prefix reference fractions calculated only after fits as diagnostics.

## Results

At 8px success, bark/graf (15 trials each), number of all-seed successful pairs in parentheses:

| PROSAC ranking | bark | graf |
|---|---:|---:|
| Raw max | 0 (0) | 5 (1) |
| Raw strong | 0 (0) | 6 (2) |
| Blank max | 2 (0) | 9 (3) |
| Blank strong | 0 (0) | 9 (3) |
| Contrast full max | 0 (0) | 5 (1) |
| Contrast full strong | 0 (0) | 7 (2) |
| Contrast matched max | 0 (0) | 7 (2) |
| Contrast matched strong | 0 (0) | 7 (2) |
| Random max | 0 (0) | 6 (2) |
| Random strong | 0 (0) | 6 (2) |
| Raw + blank anchor | 0 (0) | 5 (1) |
| Raw + contrast anchor | 0 (0) | 7 (2) |
| Raw + random anchor | 0 (0) | 6 (2) |
| Blank + raw anchor | 0 (0) | 8 (2) |
| Contrast full + raw anchor | 0 (0) | 7 (2) |
| Contrast matched + raw anchor | 1 (0) | 7 (2) |
| Random + raw anchor | 0 (0) | 5 (1) |

None of 17 ordering methods reliably rescues graf1→5 or 1→6 under the unchanged criterion. Selected representative fixed variants below: individual P90 (three seeds); note differences between scenes and sizeable seed variability. Native SIFT fails both (previous report). No selecting best trial.

| Ordering | graf5 P90 | graf6 P90 |
|---|---|---|
| Raw max | 48.40/10.07/8.36 | 463.81/invalid/506.04 |
| Raw strong | 50.10/39.15/37.15 | 23.62/55.51/117.73 |
| Blank strong | 40.12/65.50/9.42 | 13.51/11.14/44.27 |
| Contrast full strong | 33.36/16.86/48.94 | 59.79/29.67/5.61 |
| Contrast matched max | 21.07/7.50/10.69 | 103.57/159.97/143.18 |
| Random strong | 45.20/33.30/43.18 | 14.61/23.76/11.61 |
| Raw + contrast anchor | 56.16/7.73/30.31 | 14.69/25.22/70.96 |
| Contrast full + raw anchor | 46.22/65.50/49.73 | 7.73/20.40/80.92 |

At graf5 raw total true fraction 23.1%, strong top10% true 41.7%, contrast full total25.6% / top10%41.0%; random strong top10%44.4%. At graf6 raw total9.9%, strong top10%18.1%; contrast full total11.8% / top10%21.5%, random strong18.1%. Raw max initially 15.3% but top25% 7.5%, coherent false matches overwhelm. A cross-map anchor is not sufficient to improve reliability. Even confidence-enriched first subsets yield unstable model geometry: this is more than a low one-map score issue. No proof that solver search alone is the cause; reference-selected oracle only establishes potential.

## Decision

**Stop standard confidence-ranked solver as a primary rescue.** This does not imply all registration is impossible. A distinct mechanism remains: local spatial compatibility of putative matches (relative neighbor geometry instead of confidence or globally matching/deleting a feature subspace), evaluated at the same blind query count and fixed solver budget against raw/blank/random/contrast. Classical local consistency (e.g. GMS, AdaLAM) is prior art, so the gate is whether an intervention-specific effect survives a geometry-aware baseline and enables a practical SIFT-failed case. Use one frozen local geometry diagnostic, not a parameter sweep, and broaden beyond two scenes/strong learned comparator only when a justified candidate survives. If it cannot rescue reliably, close the geometric registration branch. No SPair holdout opened.

27 unit tests pass; runtime 35.33s for complete repeated pipeline plus 17 ordering arms (not isolated inference benchmark). Local result SHA256 `abc02e1d6ee432dd4c1a438bca0dc8209e92d570a3d701c673f858860379fa3f`.
