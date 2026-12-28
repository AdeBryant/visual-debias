# Phase 11: physical scale, concurrent queries and strong vector baseline

**Result:** bounded streaming and storage scale validated; no universal online acceleration or memory claim. Phase 11 is a systems study of existing features, not a new independent semantic evaluation.

## Workload and protocol

- Actual 1,357,586 384-channel DINOv3-S tokens from four previously evaluated LandCover.ai ~9K images; 32 fixed queries from two separate prior development images.
- Physical 10,000,000-row stress archive: ten 1M-row shards, cyclic repeats of the real vectors with deterministic tiny two-channel FP16 perturbations. **Not 10M independent real features.**
- Same machine, Windows CPU Faiss 1.11.0, four CPU threads for sequential requests. Native Zarr FP16 (Blosc Zstd shuffle, 4096-row chunks), original FP16 NPY, group-affine INT4/INT8. Actual aggregate file bytes including headers and product manifests. Cosine via normalized FP32 Faiss FlatIP. Independent worker processes; use self-reported OS peak working set (including mapped file pages), not system RAM. Earlier parent process sampling measured the Python launcher rather than worker; repeated frozen workload with correct measurement. No result from invalid measurement reported.
- Frozen gate: ≥25% byte reduction vs FP16 Zarr, original FP16 top-10 set recall ≥80%, same-representation ordered matches. INT4 failed original recall; INT8 passed. Neither original recall result nor exact reconstructed ranking is a new task-accuracy claim. No test-set retuning.
- Timing is local reopened/warm OS-cache behavior, not measured physical SSD bytes or production remote I/O. Raw stores opened with default digest verification each scan; Zarr/NPY do not perform a corresponding whole-file verification, so scan latency includes this security/overhead difference. Batch32 and concurrent stress timing are individual realized runs, not population p95.

## Real gallery: 1.36 million tokens

| Format | Actual bytes (MB, decimal) | Original FP16 R@10 | Flat resident build (s) | Single p95 (ms) | B32 p95 (ms) | Resident process peak (GB) |
|---|---:|---:|---:|---:|---:|---:|
| NPY FP16 | 1042.63 | 100% | 2.198 | 42.88 | 255.78 | 3.354 |
| Zarr FP16 | 961.32 | 100% | 3.268 | 40.32 | 242.60 | 3.327 |
| Raw INT4 | 293.24 | 70.63% | 2.688 | 40.30 | 246.79 | 3.341 |
| Raw INT8 | 553.90 | 98.44% | 2.473 | 40.35 | 247.59 | 3.350 |

INT8 uses 42.38% fewer bytes than FP16 Zarr. Its row iterator reduces peak during same-code index construction vs per-scene full decode (4.365→3.350 GB, 23.3%), **not** vs Zarr. Every materialized Faiss Flat index carries 2.085 GB decoded FP32 payload; sparse or spatial reconstruction is not equivalent to live index compression. The 4×8 concurrent request wall time is 506.2 ms Zarr vs 507.0 ms INT8; a single B32 was faster. All 32 ordered IDs matched per format across resident, streaming and monolithic variants where tested.

| Nonresident full scan (B32) | Latency (s) | Process peak (GB) |
|---|---:|---:|
| NPY | 1.975 | 0.462 |
| FP16 Zarr | 2.181 | 0.240 |
| INT4 | 2.509 | 0.355 |
| INT8 | 2.394 | 0.411 |

Streaming maintains low process footprint without a materialized index, but INT8 is slower and higher-memory than lossless Zarr in this workload.

## Mature vector-only control: persisted native Faiss SQ8

A scalar-quantized Faiss flat inner-product index trains on 32,768 fixed dev-scene tokens excluding the query positions, adds the same original normalized gallery, then is loaded in a new worker. Native index 521.316 MB plus 0.003 MB mapping metadata; training/add/write 0.008/1.915/0.236s; fresh reopen 0.119s; process peak after query 0.566GB. Original FP16 R@10 95.94%, single p95 52.68ms, B32 p95 460.88ms. It uses less storage and much less resident memory than our decoded Faiss Flat bridge, and reopens much faster than building Flat, although recall and warm CPU timing are worse on these fixed queries. For pure vector search, a persisted compressed Faiss index may be preferable. Our spatial-grid and ROI access plus raw/sparse coordinate semantics are distinct capabilities; no broad vector-database superiority is claimed. SQ8 uses a separate global quantizer, so this is not a same-code exactness check.

## Physical 10M stress (synthetic/repeated)

| Format | Bytes (GB) | B32 scan (s) | Two concurrent B8 (s) | Worker peak (GB) |
|---|---:|---:|---:|---:|
| NPY FP16 | 7.680 | 14.450 | 15.231 | 1.858 |
| Zarr FP16 | 7.081 | 16.254 | 20.041 | 0.417 |
| INT8 | 4.080 | 18.075 | 21.490 | 1.297 |
| INT8 (65,536 row chunks; only B32) | 4.080 | 18.577 | not measured | 0.895 |

INT8 has 42.38% smaller physical storage vs Zarr, query exactness for all 32 reconstructed rankings across two chunk sizes; FP16 Zarr vs NPY 32/32 exact ordered matches. All 16 concurrent results per format matched B32. Artificial original FP16 recall 94.06%, not independent semantic evidence. INT8 carries ~0.9–1.3 GB process peak instead of a resident 15.36 GB decoded index, but Zarr is smaller in working set and faster in this stress scenario. Large archive reopens and full scan remain bottlenecks. No new remote benchmark is claimed; see earlier collection range results for distinct controlled scenarios.

## Reproduce

The scripts under `scripts/validation_phase11/` use the existing Phase 3 feature caches (source paths and names in `build_real.py`, source hashes captured in the generated freeze plan), Phase 10 current package and Faiss dependency directory. They are benchmark harnesses for the existing workspace, not a turnkey dataset downloader. Copy them to a new `phase11-scale-v1` sibling workspace using that layout, with Python 3.12, NumPy, Zarr v3 API, numcodecs and psutil. Run `build_real.py`, `benchmark_real_rss.py`, `build_stress.py`, `benchmark_stress.py`, and `benchmark_faiss_sq8.py` in order; the stress script supports partial-resume and requires sufficient disk. No source features, model weights, query arrays, or per-query IDs are published. Aggregate build/benchmark evidence: [phase11-scale-v1.json](benchmarks/phase11-scale-v1.json). The next phase should profile verified open, decoding and search separately and measure optimized routes against these controls, not claim speed improvements beforehand.
