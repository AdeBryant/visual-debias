# Low-overlap and scarce-calibration tile correspondence gate — 2026-12-25

Kept the entire previous experiment and exactly reproduced every old per-image value. Add layout D (tile origins {0,45}², 4 tiles versus 9 in A; 3-token overlap in each dimension, all 93×93 cells covered) already present in calibration layout corner tiles, not a new calibration layout. Deployment count 4/9 =44.4% of encoder calls, **not** a measured wall-clock speedup. Train heads on layout A only, fixed same 4352 patch labels. Layout D evaluation uses same heads without retuning. Evaluate exact co-registered patch retrieval in each overlapping tile pair: sample up to 32 deterministic valid source points per directed pair across all six overlapping pairs, search **all 2304 tokens of the other tile** by cosine, evaluate true partner only afterward. No known correspondence or search-window restriction at inference for this diagnostic. Mean 292 queries/scene; 4 scenes, 1168 total. Some exact overlap samples share pixels/tiles, so scene is aggregation unit, not IID point. Drift and building IoU independently guard against feature collapse.

Single-scene fields separately fitted on each of 3 fixed train images with same 14 calibration tiles as BFD, no selecting best scene. Matched BFD position field RMS to graph for each; component gauge, no unobserved position in these images; fit residual .318–.351. Same unchanged validation.

| Method | Low overlap drift | A–D layout drift | D exact patch retrieval | D within1 token | D building IoU | D seam IoU |
|---|---:|---:|---:|---:|---:|---:|
| Raw uniform | .2974 | .0393 | 1.54% | 2.31% |31.43%|28.36%|
| Blank projection | .1153 | .0126 |39.81%|45.46%|31.72%|28.76%|
| BFD-pos | .0970 | .0109 |57.36%|64.38%|31.07%|27.70%|
| Matched BFD-pos | .0970 | .0109 |57.45%|64.47%|31.07%|27.70%|
| Graph field | .0969 | .0103 |**62.16%**|**69.52%**|31.61%|28.28%|
| Equal-RMS permutation | .3807 | .0637 |0.51%|2.57%|31.17%|27.50%|
| Single scene0 graph | .1058 | .0113 |58.30%|65.50%|31.72%|28.58%|
| Single scene0 matched BFD | .1247 | .0139 |35.02%|41.18%|30.50%|27.15%|
| Single scene1 graph | .1084 | .0117 |54.02%|61.64%|31.53%|27.69%|
| Single scene1 matched BFD | .1056 | .0135 |52.23%|60.02%|31.77%|28.29%|
| Single scene2 graph | .1184 | .0123 |48.37%|53.60%|31.42%|28.46%|
| Single scene2 matched BFD | .1166 | .0144 |44.35%|49.74%|30.19%|26.14%|

Full graph exact-retrieval beats matched BFD in **all four** validation scenes: 63.7 vs63.0,62.3 vs59.2,51.0 vs46.9,71.6 vs60.6 (percent). +4.71pp mean scene macro, +22.35pp vs blank projection, +60.62pp vs raw. One-image graph variants each outperform their matched BFD on mean exact retrieval (+23.28, +1.80, +4.02pp); one-image field needs only 14 calibration crops, no per-image fit at use. Low-overlap 4-tile graph IoU 31.61% vs 9-tile graph31.82%, negligible difference, but raw also nearly unchanged and blank4 slightly better than graph4. **No unique segmentation speedup or IoU improvement claim.** Low-overlap seam IoU all arms below dense overlap; field cannot replace sufficient local context. Within same four scenes, these are development validation results, not confirmed benchmark. The practically promising objective is robust coordinate-unknown feature retrieval from the same content encoded in different crops, not generic semantic classification.

## Gate decision

Promising positive, user informed. Freeze candidate (graph all 3 scenes, identical calibration and code, no tuning), raw/blank/BFD-pos + matched RMS controls, then evaluate on the independent official 10 Massachusetts test scenes using protocol committed before downloading/opening test labels or images. Keep other datasets' holdout sealed. After independent test, seek a separate native high-resolution visual domain to validate reuse. Primary outcome exact overlap retrieval over full target tile; segmentation is a guard and secondary utility, not claimed superior. Product value depends on independent advantage, meaningful distinct mechanism, usability, and evaluation vs established literature. Stop if independent gain disappears, not tune test. No public release or license change yet.

Full previous metrics reproduced exactly; 36 tests passed before run. Actual complete pipeline 85.94s. Local SHA256 `3d66c51986bf6ceb01a4d492dfa70c32f08ddf0dca2f5bc48a9728d71e1ccbc3`. All source labels/weights only local.
