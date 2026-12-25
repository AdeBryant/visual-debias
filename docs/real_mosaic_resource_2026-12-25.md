# Real cached-tile resource verification (2026-12-25)

The previous [large synthetic aggregation study](striped_mosaic_2026-12-25.md) isolated working buffers. This separate **real cached-feature** engineering diagnostic uses the four actual DINOv3-B 48×48×768 tiles of a previously inspected 1500px aerial validation image with explicit 1488px native crop and the reproducible three-train-scene B9 field from the [real CLI recipe](native_crop_recipe_2026-12-25.md). It is not independent accuracy evidence.

Compare dense API apply + tapered mosaic + uncompressed NPY write versus fused 16-row striped apply + tapered mosaic + uncompressed NPY write. Both write equivalent float64 features and Boolean masks, and metadata; dense is not the compressed NPZ CLI path. Three fresh processes per arm; alternate order dense/striped, striped/dense, dense/striped. Timings from start of manifest+field loading to closed output files, exclude interpreter startup, encoder, field fitting and parity check; no controlled OS disk caching or physical disk flush. Peak process working set since fresh process start, Windows psutil 5.9.0. No claim of end-to-end GPU inference speed, exact scale transfer or segmentation advantage.

| Metric (3-run median) | Dense | Striped |
|---|---:|---:|
| Peak working set (MiB) | 337.07 | 119.82 |
| Pre-load peak (MiB) | 35.52 | 35.53 |
| Load + aggregate + write (s) | 0.3080 | 0.2599 |
| Output array bytes | 53,148,361 | 53,148,361 |

**64.45% lower measured peak memory with identical feature output and coverage**; measured elapsed time 15.63% lower under this small local setup only, not a general disk/latency promise. All three comparisons have max absolute difference 0.0, 8,649 coverage, 93×93×768 float64 features, no nonfinite values. Each process uses four distinct read-only memory mapped actual DINO tiles; not the synthetic shared-array fixture.

[All repetitions and parity](../benchmarks/real_mosaic_resource_v1_aggregates.json). Local result SHA-256 `7b921dbbc7f8dd95e513e6a0819016a99ab8b61af8c13bc73452007844f93b6f`, code blob `b85e3b9a128143d223defc975dabf0610963a767`.

Reproduce after the native crop CLI workflow, from the repo root in the same working directory as generated local assets:

```bash
# On Windows, psutil needed only for this optional measurement.
python -m scripts.benchmark_real_mosaic --manifest demo_tiles/manifest.json --field position-field.npz --output real_mosaic_resource --stripe 16 --repeats 3
```

The experiment creates a new directory (six output sets on disk for three repeats); no automatic overwrite/deletion, no weights or imagery distributed. Linux uses process peak RSS via getrusage, Windows uses peak working set: not directly interchangeable. Where a real downstream consumer or deployment hardware is absent, this remains local engineering evidence, not evidence of external adoption.
