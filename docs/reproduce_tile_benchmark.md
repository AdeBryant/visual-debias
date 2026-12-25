# Aerial benchmark reproduction and local resource check

`benchmarks/aerial_test_v1.json` contains official public dataset indices, SHA-256 of exactly the train/validation/test inputs, per-scene numeric aggregate metrics and summary (not source imagery, labels, cached features, or raw correspondence lists).

```bash
# Default only the train sample + official validation (no test)
python -m scripts.download_massachusetts_subset --output mass-pilot
# Reproduce the validation check
python -m scripts.probe_tile_consistency --data mass-pilot --dinov3-repo /path/to/dinov3 --weights /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --output val-result.json
# Explicit independent test reproduction of already frozen protocol
python -m scripts.download_massachusetts_subset --output mass-pilot --split test
python -m scripts.probe_tile_consistency --split test --data mass-pilot --dinov3-repo /path/to/dinov3 --weights /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --output test-result.json
```

DINOv3 source pinned 6876159a11b4df116f30f667f8c9888617df0751. Validated environment Python existing torch2x, PyTorch2.3.1/CUDA12.1, RTX4080 SUPER16GB, NumPy1.26.4/SciPy1.13.1/OpenCV4.10.0/scikit-learn1.4.2. Download your own authorized weight; never expect the code to ship it.

Engineering API and frozen academic fit use the same 3 train images and layout; max absolute field element difference **3.4773e-9** (float32 unit inputs in research code, float64 renormalization guard in generic API), RMS0.409162, same connected components/residual. API fit uses sparse graph, default independent scene IDs tracked. Reusable field saved privately on the development machine (not committed).

Local CPU microbenchmark on one actual DINOv3-B 48×48×768 tile, 5 warmups /30 repeated operations, no encoder or disk I/O, no isolated hardware benchmarking claim:
- Raw normalization median 5.88 ms (P90 6.01)
- Field API apply median 17.47 ms (P90 17.85), extra ~11.58ms; includes validation and second normalization
- Field 14,155,776 bytes in float64 (≈13.5 MiB); one fixed shared field, no per-tile learned parameter growth.
- CLI calibrate/audit loads at most one scene at a time; arrays mmap-loaded, albeit normalization creates numeric arrays per scene. Mosaic does allocate full canvas; ultra-large out-of-core mosaic isn't implemented.

40 tests pass after streaming change; timing script `scripts/benchmark_tile_api.py` is optional and takes local field/tile. This measures actual current interface not GPU latency or end-to-end speedup. Independent test remains a frozen result, not retuned after publication.
