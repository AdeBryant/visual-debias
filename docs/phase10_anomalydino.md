# Phase 10 — common feature rows and real AnomalyDINO integration

**Decision (2026-12-28): frozen INT4 persistence passed its bounded downstream gate on one independently selected VisA PCB1 subset.** Ship a small common row-iteration API and optional Faiss example, not a new anomaly detector, faster Faiss kernel, universal codec, or claim of external adoption.

## A common ingestion surface

Both formats returned by `open_feature_array(path, scene=...)` now implement `iter_rows(chunk_rows=...)`, yielding `FeatureRowBatch(coordinates, values)` with integer (y,x) grid positions and reconstructed FP32 values. RawFeatureArray preserves reconstructed raw amplitude; sparse invalid cells are omitted and valid zero rows retained. SpatialPQArray returns its existing normalized reconstruction and every dense grid cell. The reader's `representation` field distinguishes the two. No implicit conversion or norm correction is performed. Chunk count bounds **decoded output vectors**, not total scratch or process RSS; spatial ROI decoding has block overhead. Store verification remains enabled by default.

```python
from visual_debias import open_feature_array
with open_feature_array("feature-store") as reader:
    print(reader.representation)
    for batch in reader.iter_rows(chunk_rows=512):
        positions, features = batch.coordinates, batch.values
        # Feed the decoded vectors to a downstream classifier/index.
```

Tested optional CPU Faiss bridge: [examples/faiss_bank.py](../examples/faiss_bank.py). It populates a new IndexFlatL2 with bounded decoded batches. Use an explicit metric: L2 preserves raw reconstructed amplitudes and rejects normalized stores; L2_normalized renormalizes using Faiss itself. Sparse grid positions are not equivalent to Faiss ordinal IDs; applications needing coordinates must use the iterator's returned positions to map IDs. This example does not shrink Faiss's internal FP32 index or change queries. It reduces the opportunity to materialize an additional full decoded feature matrix prior to add, but peak RSS is not measured here.

## Actual upstream implementation and selected protocol

[AnomalyDINO](https://github.com/dammsi/AnomalyDINO/tree/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0), WACV 2025 authors' Apache-2.0 implementation, pinned commit dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0. [Official DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8), native S/14 checkpoint, strict weight loading via local-source subclass, shorter-edge 448; actual native preprocessing, DINO feature extraction, masking, unmodified detector and native CPU Faiss 1.11.0 IndexFlatL2. Torch 2.6+cu124 on RTX 4080 SUPER; 4 CPU threads. Informed preprocessing, test masking enabled, reference masking and rotation disabled, k=1, L2_normalized, seed 20261228. The only local override for model loading pins official source/weights. Capture bank at native add seam and the actual query batches/distances/maps. The replay uses the same native Faiss L2 squared distance divided by 2 and the upstream mean_top1p. Before adding a reconstructed normalized bank, use the same native Faiss L2 normalization. Both FP32 persisted baselines reproduced every native image score exactly. Fixed native 95th-percentile score threshold uses separate normal train calibration, not test labels. All map masks recovered unambiguously from original native nonzero entries and exactly matched actual ordered native distance/2; this method would not be valid for zero-valued valid queries.

Development: prior VisA candle category only (16 normal train reference, 16 disjoint normal train calibration, 24 normal and 24 anomalous official test images). Gate set before opening independent PCB1 features: at least 25% smaller persisted bytes than FP16 Zarr, at most 1 pp loss each in image AUROC and AP, at most 2 pp patch-grid AP loss, at most one additional total classification error at the native-only threshold. Patch truth is area-positive ground-truth mask resampled to the native patch grid, not the official full-resolution segmentation metric. Both product INT8 and INT4 qualified on candle; select smallest product bank, INT4 group64, **freeze before downloading PCB1 test pixels**, no later INT8 fallback or parameter change. Fresh PCB1 category fixed by official split hash ranking (16 normal train reference/16 other train calibration/32 normal official test/32 abnormal official test). It is a category-disjoint **64-image subset**, not the full VisA benchmark. Public [VisA](https://github.com/amazon-science/spot-diff) data accessed from official CC BY 4.0 TAR via byte ranges (128 selected image/mask files, 466,385,750 response bytes, 66 requests including indexing probes). No raw third-party data or weights bundled. Archive download and frozen profile recorded in [aggregate results](benchmarks/phase10-anomalydino-v1.json).

## Evaluation: product formats vs genuinely persisted baselines

Bank sizes include the common provenance and product integrity metadata. FP32/FP16 Zarr baseline uses Blosc Zstd plus shuffle, 256-row chunks. The same-code Zarr control stores the exact same packed codes, offsets and scales, and decodes bit-identical to the product before re-normalization. The FP32 NPY comparator is persisted and reopened, not just a rebuild-skipping comparison. All live indices materialize decoded FP32 plus a Faiss copy. Times are new-reader warm-cache open + native add (five repetitions) and per-image Faiss batch search, not overall image inference or physical disk throughput.

| Workload / store | Actual bytes | p95 reopen+add ms | p95 native batch ms | Image AUROC | Image AP | Patch AP |
|---|---:|---:|---:|---:|---:|---:|
| Candle FP32 NPY | 27,525,657 | 7.70 | 20.37 | .97222 | .96762 | .56277 |
| Candle FP32 Zarr | 24,737,103 | 33.83 | 20.06 | .97222 | .96762 | .56277 |
| Candle FP16 Zarr | 12,666,291 | 45.05 | 20.80 | .97222 | .96762 | .56277 |
| Candle INT8 | 7,313,174 | 33.72 | 20.35 | .97222 | .96762 | .56322 |
| Candle INT4 frozen | 3,872,534 | 36.98 | 20.31 | .97049 | .96615 | .56128 |
| Candle identical INT4 codes Zarr | 3,522,554 | 90.96 | 20.97 | .97049 | .96615 | .56128 |
| PCB1 FP32 NPY | 32,244,249 | 8.58 | 21.02 | .94141 | .94867 | .47233 |
| PCB1 FP32 Zarr | 28,858,099 | 38.73 | 21.95 | .94141 | .94867 | .47233 |
| PCB1 FP16 Zarr | 14,838,700 | 50.25 | 21.53 | .94141 | .94867 | .47233 |
| PCB1 frozen INT4 | 4,536,086 | 40.40 | 24.05 | .94238 | .94968 | .47181 |
| PCB1 identical INT4 codes Zarr | 4,128,527 | 105.50 | 23.97 | .94238 | .94968 | .47181 |

PCB1 independent outcome: 69.43% less storage than FP16 Zarr, 19.59% lower p95 reopen+add in this warm experiment, near-identical aggregate downstream quality (AUROC +0.098 pp, AP +0.101 pp, patch AP -0.052 pp). Native FP32 NPY remains fastest to reopen, native live Faiss query is not accelerated and was slower for product INT4 on PCB1. The same-code Zarr was smaller but more expensive to reopen. At fixed calibrated threshold PCB1 FP/FN changed from 6/4 to 8/2: same total errors but more false positives; candle 1/11 to 1/9. Neither qualifies as a reliable accuracy increase or deployable operating point. PCB1 original reference neighbor ID agreement .89767, native distance-error p95 .00625 and image score-error p95 .00494; not an exact-original guarantee. No additional held-out codec selection. All full tables including INT8 dev control and same-code bytes are in the aggregate JSON.

## Minimal native Faiss integration

The native upstream add seam accepts a contiguous FP32 bank. Persist the native bank after its normalization, then build the same new Faiss Flat index using the example; leave the detector's query/masking/scoring code unchanged.

```python
import faiss
from visual_debias import open_feature_array, write_raw_features
from faiss_bank import add_to_faiss_flat  # examples directory on Python path

# bank is the native reference feature matrix already normalized by Faiss.
write_raw_features("reference_cache", bank[None, :, :], bits=4)
with open_feature_array("reference_cache") as reader:
    idx = faiss.IndexFlatL2(reader.shape[-1])
    add_to_faiss_flat(idx, reader, metric="L2_normalized", chunk_rows=512)
# Continue exactly the upstream query normalization/distance convention.
```

The frozen product INT4 bank was reopened through this public iterator and actually added to the native CPU Faiss Flat: for each of 128/512/4096-row batches, reconstructed vector sequence matches full decode+add bit-for-bit. All 64 candle and 80 PCB1 actual test+calibration query **batches** matched the same-code monolithic Faiss results exactly, distance and ID, including all patches per batch; 432 batch comparisons. This validates same-code execution, not exact original neighbor search. A separate raw unnormalized L2 fixture checks no amplitude loss by an extra implicit normalization (besides lossy codec). For 128-row ingestion the output block is at most 196,608 bytes at D384; the Faiss index still holds 27.53/32.24 MB FP32 vector payload, and no peak-process-memory or live-speed gain is claimed.

## Existing samples regression

New row API reproduces old ROI exactly on all 135 real μSAM tile stores and 15 real paired native prompt decodes (same reconstructed features, same SAM mask/candidate); five real Slideflow feature grids (one prior dev + four prior held-out, 12,580 QC-valid rows), 160 ordered reconstructed-space Top-10 tests, fixed head parity on the two label-eligible slides. These are regression tests, not additional independent new quality evidence. Existing 90 local unit tests passed, including row iteration for dense/sparse/normalized, zero handling, Dask/Xarray and existing GPU paths.

## Reproduction

[Scripts](../scripts/validation_phase10) are research harnesses, not production integration patches. Copy the scripts to a dedicated Phase10 work directory (fixed output names, no existing valuable outputs); provide pinned AnomalyDINO and DINOv2 source checkout directories with commit suffix matching scripts, original official ViT-S14 checkpoint (see upstream GitHub), isolated Faiss CPU 1.11.0 dependency, VisualDebias package at phase10/package and the Phase8 package/cache and native Phase7/8 extraction layouts in sibling directories. Phase3 candle dev input uses the already selected prior pilot in feature-codec-phase3-dev-v1/visa-industrial-pilot-v1, including official split CSV and prior selection plan. Run prepare_dev.py, capture_native.py, persist_dev.py, then download_holdout.py (writes the holdout lock first if passing; do not run before a dev lock), capture_heldout.py, persist_heldout.py, bridge_check.py (phase10/package/examples on path), and real_row_regression.py. The benchmark's upstream sources and downloaded dataset are not included. Aggregate JSON intentionally excludes individual image scores and filenames; saved local metadata and SHA-256 hashes establish the frozen selection. Neither an official integration PR to AnomalyDINO nor external user adoption has been claimed.

Next: scale testing, bounded-memory and concurrent workloads with exact-in-reconstruction baselines and realistic storage conditions.
