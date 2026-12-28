# Phase 8 — raw feature fidelity and application validation

**Result (2026-12-28):** a narrower but useful second backend, `RawFeatureArray`, is justified. Frozen INT8 passed an independent real μSAM workload. Frozen INT4 preserved original-neighbor rankings adequately on four independent real Slideflow whole-slide feature grids, and passed the frozen downstream classification gate on the one slide with eligible positive tiles. Three of four WSI slides were not evaluable for the labeled task after native quality control. We do not claim universal plug-and-play equivalence, clinical performance, novel scalar quantization, or external user adoption.

## Why change representation?

[Phase 7](third_party_probes.md) used low-rank unit-direction spatial PQ plus raw norms. It failed the raw SAM decoder consistency gate; the Slideflow annotated-gallery original FP32 R@10 was about 47%. Exact-in-compressed-space ranking was not exact against original features. Rather than add project-specific patches to normalize every vector, Phase 8 tested conventional 64-channel group-affine scalar quantization directly on raw values, with a row-addressed sparse layout and explicit geometry. This preserves original feature amplitude up to quantization error and decouples arithmetic fidelity from spatial access. It is a systems improvement, not a novel quantizer.

## Frozen development gates and adverse results

Data and upstream code are the same actual Phase 7 projects: [μSAM](https://github.com/computational-cell-analytics/micro-sam) v1.9.2 with official Meta SAM1 ViT-B checkpoint (SHA256 ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912) and [Zenodo organoid data](https://zenodo.org/records/14036957), CC BY 4.0; [Slideflow](https://github.com/jamesdolezal/slideflow) 3.0.2, actual native WSI extraction and torchvision ImageNet ResNet50 postconv 2048D features, [CAMELYON16 official AWS data](https://registry.opendata.aws/camelyon/) CC0. Torch 2.6.0+cu124, torchvision 0.21, NumPy 2.2.6, Zarr 3.0.8 on Windows RTX 4080 SUPER. No model weights or data are bundled. See [Phase 7 protocol](third_party_probes.md).

Four development profiles: INT8, packed INT4, INT4 with two largest error coordinates restored to FP16 per group, and mixed residual4/INT8/FP16 fallback at relative row L2 0.04. The groups were fixed at 64; compression never uses task labels. All on-disk metadata, scales, offsets, mask and coordinates were charged. Held-out tests were unavailable until profiles passed development gates. Selected fixed simple profile with lowest bytes among passing candidates; no holdout retuning.

- SAM `im2` dev: 30 nonempty native masks. Gate: bytes <=80% of FP16 Zarr and <=50% native, median paired mask IoU >=.99, p05 >=.95, no disappearance, warm p95 click latency <=1.10× FP16 Zarr. Frozen INT8 passed (median 1.0; p05 .99538; 10.034MB vs 16.030MB FP16). INT4 and residual4 failed badly on mask tail (p05 .278/.279); adaptive fell back to INT8 for every row and was larger. Do not use INT4 by default for decoder activations.
- Slideflow `tumor_084` dev, 3145 valid, 3065 annotation-eligible; fixed train head on `tumor_091`. Gate: <=80% FP16 Zarr bytes; balanced accuracy loss <=1 pp, AUROC loss <=.01, semantic P@10 loss <=1 pp, original-neighbor R@10 >=.80 and ROI p95 <=1.10× FP16 Zarr. INT4 passed (R@10 .94375, 3.744MB vs 6.201MB, unchanged semantic P@10); residual4 passed but larger, INT8 R@10 .996875 but exceeded Zarr bytes, mixed policy R@10 .98125 missed size gate. Frozen INT4 selected. The labeled gallery excludes ambiguous annotations; all-valid results are reported separately.

## Independent actual μSAM prompts

The 15 official independent organoid test frames (1040×1408 each; 9 native tiles, 512px tiles/128px halo) were first opened after the dev gate. Replay actual upstream `precompute_image_embeddings` and `segment_from_points` using fixed click traces selected from expert masks solely to choose prompt points (small/thin/large/seam and mixed). The comparison is paired with the same model's native prediction, **not segmentation accuracy versus clinical ground truth**. No GPU/CPU precision or model change was made.

| Storage | Actual bytes | Warm p95 per click (ms) | Median paired IoU | p05 | Minimum IoU |
|---|---:|---:|---:|---:|---:|
| Actual native FP32 Zarr | 505,787,002 | 15.177 | — | — | — |
| FP16 Zarr (production replay) | 239,367,514 | 14.363 | 1.00000 | .99895 | .87354 |
| RawFeatureArray INT8 (production replay) | 150,554,670 | 14.336 | .99911 | .99151 | .65260 |
| Same-code INT8 Zarr (earlier paired prototype replay) | 132,012,632 | 20.678 | .99911 | .99151 | .65260 |
| mmap INT8 prototype (same paired run) | 150,502,677 | 14.098 | .99911 | .99151 | .65260 |

Product output equals the prototype at **all 135 native tiles**, and actual decoder replay across 434 nonempty native masks reproduced identical quality. 0 disappearances, 6 candidate-score argmax switches (FP16: 1). The production store was 37.10% smaller than strong FP16 Zarr and 3.36× smaller than native; latency approximately unchanged versus FP16. Same-code compressed Zarr is **smaller** than row storage but had substantially higher click p95 in the earlier paired run. Mapped-row storage optimizes a different point on the Pareto frontier. The worst-case mask remains a real limitation. Protocol is a headless adapter, not a released μSAM upstream plugin.

## Independent actual Slideflow grids

Native whole-slide pipeline with Otsu QC, level0 extraction and documented secondary prefilters disabled, same as valid Phase 7 experiment. All requested QC-valid tiles were delivered. No clinical-use claim; fixed logistic head is only a feature fidelity probe. Original first two official test slides had no geometric overlap between their positive polygons and any QC-valid tile. This makes the prespecified label-based gate unevaluable, not evidence of codec failure. Without changing precision, model, tile size, head or label threshold, one bounded supplement was selected *before its feature extraction*: among official annotated test slides excluding initial two, require XML positive polygon area at least 30×565² pixels and TIFF <=2GB, then choose smallest two TIFFs by bytes/tie ID. Both original files and supplement retained; official published MD5 verified. `test_079` also had zero label-eligible positive tiles; `test_001` had 90 positive, 2328 negative, 12 ambiguous native valid tiles. No more slides were searched.

For all four independent slides the storage and geometry test uses **every** QC-valid native tile, including ambiguous labels. 32 train-origin queries per grid. R@10 is overlap with exact FP32 cosine original ranking, not compressed-domain self-consistency. The released search scans reconstructed vectors in bounded chunks; all 128 independent queries exactly matched reconstructed full ranking. Timing is warm local ROI p95, 4×4 native grid, not SSD/network cold read or end-to-end pathology inference.

| Slide | Pixels W×H | Valid tokens | Original R@10 | API / FP16 Zarr MB | ROI p95 API / Zarr ms | Labeled task evaluable |
|---|---:|---:|---:|---:|---:|---|
| test_065 | 77824×53760 | 3854 | 98.13% | 4.571 / 7.521 | 0.134 / 2.844 | No (0 positive) |
| test_046 | 61440×89600 | 1291 | 97.19% | 1.583 / 2.588 | 0.128 / 2.762 | No (0 positive) |
| test_079 | 102400×86016 | 1860 | 96.56% | 2.292 / 3.770 | 0.124 / 2.856 | No (0 positive) |
| test_001 | 86016×89600 | 2430 | 97.81% | 2.946 / 6.021 | 0.124 / 2.750 | Yes (90 positives) |

Total **11.392 MB vs 19.899 MB** (−42.75%); mean of four R@10 97.42%; empirical top20 shortlists contain all original top10 for these 128 queries. No original exactness guarantee from this empirical observation. Full raw FP32 NPY mmap ROI remains faster (~0.043–0.047ms). The bounded reconstructed scan p95 is about 13.8–41.3ms (not an acceleration over resident raw BLAS). Thus the demonstrated value is sparse raw-feature storage, local ROI and fidelity, not full-scan speed.

On the evaluable `test_001` only, native vs INT4 fixed-head balanced accuracy 85.169% / 86.151% and AUC .96310 / .95961; semantic P@10 unchanged .85625; original labeled R@10 .978125; 99.5037% raw decisions agree. The frozen gate passed. This single slide does **not** establish class performance across diverse independent slides. The production output exactly matched the prototype and had all-valid R@10 .978125. On the equal-code Zarr control, size 1.383MB vs row prototype 2.935MB, p95 ROI 8.256ms vs row 0.152ms (FP16 Zarr 2.758ms; raw NPY .015ms). Zarr is smaller; mapped row is faster for this particular small ROI trace. Three other labeled gates remain unevaluable and are explicitly retained.

## Next research hypothesis, not a release claim

Development-only original-space refinement diagnostic: store a conservative upward-rounded per-row cosine-direction reconstruction error bound (4 bytes per row). Given a unit query, bound original score by reconstructed score ± direction error. If an original FP32 archive exists, initial coarse top-k originals establish a lower threshold, then refine all remaining candidates whose upper bound can meet it. On the existing dev WSI's 3145 valid rows, 32/32 ordered original top10 matched, median candidates 149.5, p95 326.1, max 395. Empirical top20 coverage was already 100%. This only establishes a candidate-count diagnostic; not deployed, no timing or storage win claim. A standalone exact-original store would have to charge the retained original representation and reading it. No further holdout tuning was performed.

## Reproducibility and scope

[Aggregate machine-readable results](benchmarks/phase8-fidelity-v1.json). [Raw API](raw_feature.md) and [validation scripts](../scripts/validation_phase8). Python 3.12 research environment, the exact upstream versions of Phase 7 and original data/weight manifest; user must obtain data and checkpoint via original sources and observe those independent licenses. The scripts are independent of the core package; install the package from checkout (`pip install ".[arrays]"`) and upstream research dependencies. Set both environment variables to **absolute** directories:
- `VISUAL_DEBIAS_PHASE7_ROOT`: prior Phase 7 data workspace, including organoid official split1/test_split, verified SAM1, slideflow-camelyon-data, sam1-meta-phase7 and slideflow-pilot-level0 native train/dev.
- `VISUAL_DEBIAS_PHASE8_ROOT`: new writable workspace. This keeps original files unchanged.

In sequence, from the checkout:
```bash
python scripts/validation_phase8/probe_dev.py both
# inspect gates; the following uses exactly the frozen INT8/SAM and INT4/Slideflow
python scripts/validation_phase8/probe_heldout.py both
python scripts/validation_phase8/production_probe.py both
# only the fixed supplemental WSI selection, no model-result screening
python scripts/validation_phase8/select_repair_wsi.py
python scripts/validation_phase8/range_repair_wsi.py
python scripts/validation_phase8/repair_evaluate.py
python scripts/validation_phase8/refinement_dev.py
```

The new package supports arbitrary positive channel counts with last-group padding, valid-zero preservation, exact mask and coordinate access, immutable checksums, dense/sparse mmap ROI, NumPy/Xarray/Dask and bounded top-k; existing normalized SpatialPQ remains unchanged. Windows local 88/88 unit tests passed including optional arrays and real GPU adapter regression; platform CI is separately recorded in the PR. External independent user adoption and actual国产 GPU validation remain open. The project cannot yet guarantee per-image task fidelity just from relative feature error, and its conventional quantization alone does not make a novel paper.
