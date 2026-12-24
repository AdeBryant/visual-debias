# End-to-end blind registration gate — 2026-12-25

## Predeclared protocol

Two already selected Oxford VGG affine scenes, bark and graf, image1→views2–6. Native SIFT detector/descriptors (OpenCV default), L2 two-neighbor ratio .75 on native images, coordinates mapped into the same 768×768 evaluation system using pixel-center resize map, not stretching images for SIFT. DINOv3 frozen square BICUBIC features, 48×48 grid; 38×38=1444 source-only interior points fixed before data, all 2304 target candidates. **No source-query filter based on reference visibility**; no reference boxes, H or fit-specific ground-truth thresholds in proposals. Three readouts for each map: grid argmax, mutual nearest using all source tokens, fixed Gaussian decoder. Raw, full blank, full contrast, previously calibrated matched contrast, and rank20 random full controls. Same rank/strengths and calibration as prior study. Each proposal list uses [OpenCV USAC](https://docs.opencv.org/4.5.1/d1/df1/md__build_master-contrib_docs-lin64_opencv_doc_tutorials_calib3d_usac.html) uniform sampling MAGSAC score, 5000 max iterations, confidence .99, threshold 8px in common resized coordinates, fixed random states 0/1/2, isParallel False; identical solver and settings across arms. No choosing best seed. OpenCV 4.10.0. All fits run **before opening H_GT**.

Reference H maps original source→target, resize conjugation verified. Transfer error compares predicted vs reference H on deterministic 21×21 forward and backward overlap grids (16px interior, reference overlap used only here), not training-match residual. Concatenate forward/back reference distances; success defined by P90 <=8px and separately <=16px. Failed/invalid/singular maps count as failed, not dropped. Count true proposals at forward 8px after fitting, distinct destinations, occupied 4×4 cells source/target, actual true fit inliers versus estimator consensus. Separately labeled oracle direct least-squares fit only for failed results with ≥4 true matches and ≥4 source/target tiles and distinct points; attribution only, never used as results. Ten views of two scenes are **not independent scene replications**.

## Actual registration

Each scene 5 pairs ×3 seeds=15 fits. Entries are success8 / success16; all-seed success8-pairs in parentheses.

| Map / readout | bark | graf |
|---|---:|---:|
| SIFT native ratio | **15/15 (5)** | **9/9 (3)** |
| Raw grid | 0/1 (0) | 6/9 (2) |
| Raw mutual | 0/0 (0) | 5/9 (1) |
| Raw Gaussian | 0/0 (0) | 0/5 (0) |
| Blank full grid | 1/1 (0) | 9/10 (3) |
| Blank full mutual | 3/3 (1) | 8/9 (2) |
| Blank full Gaussian | 2/2 (0) | 1/9 (0) |
| Contrast full grid | 0/2 (0) | 7/11 (2) |
| Contrast full mutual | 0/3 (0) | 6/9 (2) |
| Contrast full Gaussian | 0/0 (0) | 2/6 (0) |
| Contrast matched grid | 0/3 (0) | 8/11 (2) |
| Contrast matched mutual | 0/3 (0) | 6/9 (2) |
| Contrast matched Gaussian | 0/0 (0) | 1/7 (0) |
| Random full grid | 0/3 (0) | 5/9 (1) |
| Random full mutual | 0/2 (0) | 3/11 (1) |
| Random full Gaussian | 0/1 (0) | 0/4 (0) |

Main fixed proposed projection does not beat native SIFT. SIFT solves all bark and graf1→2/3/4 at 8px every seed. On bark1→2 raw has 133 correct proposals/1444, blank 278; blank mutual succeeds 3/3 but SIFT better. Bark1→3..6 have extremely low or clustered DINO true proposal counts (e.g., contrast full 16,8,44,19/1444, mostly <=3 target cells); direct oracle skipped under fixed spread rule. No spatial correction rescues these.

**A genuine residual application gap:** SIFT fails graf1→5 and graf1→6 every seed with only 4/87 and 3/49 true proposals respectively; DINO has substantially more distributed true candidates, but poor solver output. Grid-only rows below show the true proposal count, oracle P90 if fit from known true matches, and actual P90 for seeds 0/1/2 (px):

| Pair/map | True proposals | Oracle P90 | Blind P90 |
|---|---:|---:|---|
| graf5 raw | 334 | 2.86 | 65.50/49.39/16.31 |
| graf5 blank | 335 | 2.23 | 30.60/41.45/11.86 |
| graf5 contrast full | 369 | 1.86 | 40.32/43.70/12.14 |
| graf5 contrast matched | 358 | 1.98 | 4.73/45.41/13.55 |
| graf5 random | 343 | 2.52 | 45.20/52.91/16.35 |
| graf6 raw | 143 | 4.67 | 151.99/76.95/98.16 |
| graf6 blank | 162 | 3.37 | 75.37/63.50/47.98 |
| graf6 contrast full | 171 | 2.51 | 60.31/212.88/13.76 |
| graf6 contrast matched | 157 | 3.19 | 51.54/78.82/30.10 |
| graf6 random | 145 | 3.34 | invalid/74.93/125.45 |

On graf5 contrast full, all 369 reference inliers span 16 source/8 target tiles (262 distinct target cells); graf6 171 span 13/7 (110 distinct). For graf5 raw seed1, model regards 227 as fit inliers, but only 81 are true at threshold; graf6 contrast-full seed1 141 fit inliers, only 49 true. Thus substantial **coherent wrong consensus / robust fitting difficulty** as well as coarse quantization, not merely no useful DINO proposals. Oracle is an upper-bound attribution, not a deployable result. Contrast-matched covers *one seed* on graf5 at 8px while SIFT fails, contrast-full one seed on graf6 at 16px, neither a stable rescue. Raw vs contrast differences on those two selected views are descriptive, not a reliable new method.

## Decision

Close generic registration superiority claim: SIFT far stronger on ordinary bark/graf easy views. The hard-view residual is a concrete next opportunity not available from point-hit alone. Test a **single matched-budget solver gate**: compare conventional confidence-ordered PROSAC with uniform MAGSAC using raw/blank/contrast, plus fixed balanced or cross-map agreement confidence if warranted. Keep proposals and threshold frozen; log true fraction/coverage and false consensus, no best-seed selection or truth-based routing. Only advance an intervention-specific candidate that consistently recovers a SIFT-failed view beyond raw/common ordering; then verify on additional author-hosted sequences or a distinct task. If strong raw/standard solver already solves or candidates cannot beat it, do not dress up solver choice as novelty. Holdout remains sealed.

26 unit tests passed. Full pipeline 20.26s (includes nine calibration photos, native SIFT, all map/solver arms; not method latency). Result local SHA256 `fc12a31704635b2eec32f863e712cea7cac10d5000a940eb0c624520d01c0e2c`. No third-party dataset, weights, or correspondence records committed.
