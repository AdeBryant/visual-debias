# Changelog

## 0.6.0rc1 — 2026-12-28 (research release candidate)

- Shared bounded feature-row interfaces; tested real AnomalyDINO reference bank ingress and negative original-exact refinement result.
- Real 1.36M-feature and physical repeated/perturbed 10M stress validation with FP16 Zarr, NPY and native Faiss SQ8; retain failed INT4 recall gate and adverse memory/latency outcomes.
- Optional `RawFeatureArray.iter_torch_rows`: packed INT4/8 codes transferred before device-side raw reconstruction; bitwise CPU/CUDA parity in real and synthetic tests; existing raw, normalized, Xarray and CPU search semantics unchanged.
- First-use synthetic sparse feature walkthrough and current bilingual documentation. NVIDIA verified; MetaX and independent external adoption not verified.


## 0.5.0 — 2026-12-28

- Add immutable raw INT4/INT8 feature array storage with native sparse masks, optional coordinates, and raw feature magnitude preservation.
- Expose shared array opening, NumPy basic indexing, Xarray `rawfeature` and Dask integration; retain existing normalized SpatialPQ format/API.
- Add bounded-memory exact reconstructed cosine/negative squared L2 search, integrity checks and tests.
- Document frozen Phase 8 real upstream evaluations, including strong equivalent-code Zarr comparison and limitations. Conventional group-affine quantization is used rather than claiming a novel codec.

## 0.4.0 — adaptive and collection exact compressed-domain CPU search (research candidate)

- Explicit serial-I/O profile, cost-aware coalesced range reads, small/full fallback, bounded per-query page cache and exact-scored global threshold across shared dictionaries.
- Budgeted batch residency admission, CPU Python and CLI APIs with same compressed score and deterministic scene-name/raster ties. Existing index format and CUDA code unchanged.
- Three independent full-scene DINOv2 feature maps, 1.32M real tokens; loopback HTTP controlled cost and batch experiments, negative cases retained. No broad ANN, production network or external adoption claim.

## 0.3.0 — array ecosystem integration (research candidate)

- Read-only normalized-embedding array protocol, standard Xarray backend entry point and Dask chunked computations with standalone or shared-dictionary paths.
- ROI-only open avoids full-scene raster-order, inverse-order and block-id tables.
- New real-library slicing, threading, serialization and optional integration tests; downstream Xarray/Dask cache-reuse benchmark against FP16 NPY and Zarr.
- Neither third-party adoption nor raw-activation equivalence is implied.

## 0.2.1 — shared-dictionary collections (research candidate)

- Lossless packing with one identical dictionary across multiple feature maps, collection CLI and integrity/parity tests.
- Frozen independent VisA pilot preserves anomaly quality, but the original standalone-index storage gate failed and dense scanning was slower. Subsequent engineering-only packed layouts achieve 12.30–12.50× actual FP16 storage reduction; no test retuning or claim of universal speedup.

## 0.2.0 — SpatialPQ research candidate (not a tagged release)

- Model-agnostic train-only spatial residual PQ, block-major range-addressable storage, CPU reference and optional CUDA encode/search, independent ROI decoding, file integrity checks and deterministic compressed-domain certified retrieval.
- Added fit/encode/inspect/ROI/search CLI, no-weight demo and benchmark, and cross-platform tests including edge blocks, ties, invalid inputs and optional CUDA parity.
- Frozen five-scene independent DINOv3 B/S evidence supports narrower bandwidth/storage-constrained retrieval efficiency; B met all pre-registered gates, S missed macro-AP noninferiority. No universal semantic or resident-GPU speed claim. See [SpatialPQ evidence and limitations](docs/spatial_pq.md).

## 0.1.0 — release candidate (not a tagged release)

- Overlap-calibrated additive position field, explicit per-component gauge,
  guard against mismatched encoder identity, invalid tokens and collapsed vectors.
- Geometry-only preflight before encoding, same graph support as calibration;
  documented connected/isolated layout examples.
- Python API and CLI for calibration, independent audit, application, dense and
  row-striped mosaic output, optional CUDA-resident PyTorch adapter, optional
  user-supplied DINOv3 input adapter.
- Synthetic no-weight end-to-end walkthrough, benchmark manifests, source-only
  Apache-2.0 distribution, independent public Windows and Linux verification.
- Real paired low-overlap retrieval evidence on aerial and natural images.
  No proven known-origin segmentation, blind registration, multi-gallery
  automatic-retrieval, arbitrary overlap, or other backbone-family advantage.
- Development and negative results retained; third-party assets excluded.

See [ROADMAP](ROADMAP.md) for laboratory and release-readiness gates. The versions below are historical research candidates; package metadata versions do not imply a tag or package-index publication.

### 2026-12-25 candidate updates
- Added explicit native-pixel top-left crop and optional Boolean token-canvas mask to DINOv3 adapter, shared preflight/extraction geometry, metadata and regression tests. Verified real 27-crop field and end-to-end local CLI smoke test.
- Added frozen independent actual author DVT comparison (primary threshold missed; all planned arms retained) and real cached-tile same-format NPY resource benchmark with exact parity.
- Updated seed-project evidence and cross-platform CI. Source remains a research release candidate; no tagged release or package-index publication claimed.
