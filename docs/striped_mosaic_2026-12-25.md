# Row-striped mosaic: bounded feature-canvas working memory

## Purpose

The original dense `mosaic_scene(apply_scene(...))` normalizes and copies all scene tiles and allocates a full float64 feature canvas twice (plus normalization temporaries). At 312×312 tokens and 768 channels, two full float64 canvases alone require about 1.11 GiB; this is an allocation calculation, not a measured peak. Row-striped mosaicking limits the feature accumulator and output to a configured number of rows and performs tile validation and field application on demand.

```python
from visual_debias.striped_mosaic import iter_mosaic_stripes, write_striped_mosaic
for first_row, features, covered in iter_mosaic_stripes(
    scene, field=field, encoder_id=field.encoder_id, strength=.5,
    taper=True, stripe_rows=16
):
    # Run a pixelwise downstream head or write the current stripe.
    # Do not retain all the chunks if memory is limited.
    pass

write_striped_mosaic(scene, "out_dir", field=field,
                    encoder_id=field.encoder_id, taper=True, stripe_rows=16)
```

Pass no field for raw features. No unknown-origin alignment is performed. Taper is defined on the original tile, not on each new stripe. The CLI uses a new output directory for striped mode; default dense `stitch` still produces a compressed NPZ.

```bash
visual-debias stitch --manifest independent.json --field position-field.npz --taper --stripe-rows 16 --output out_dir
```

Outputs are `features.npy` (H×W×C float64), `valid.npy` (H×W boolean coverage), and `metadata.json` written last only after all rows succeed. Existing directories are rejected. A directory missing metadata is incomplete. NPY output can be read using `np.load(..., mmap_mode="r", allow_pickle=False)`. Files are uncompressed; make sufficient disk space available. For the smallest memory, consume stripes directly without writing the full feature image. The cost of the input arrays or their OS-mapped pages, field, mask and index metadata remains; no guarantee about operating-system page cache or arbitrary giant images.

## Numerical and error checks

On a deterministic masked scene with irregular tile insertion order, four-way overlap, holes and a completely uncovered stripe, the striped and dense arrays matched within 1e-13 absolute/relative tolerance: both taper modes, 1/3/4/5/32 rows, raw and corrected with strengths 0/.37/1. Coverage was exactly identical and uncovered output exactly zero. Tests also check invalid origin/strength/identity, zero-norm collapse, mixed 2D/3D memory-mapped input, NPY round trip, exclusive creation and no completed metadata after a late invalid row.

Linux/Python 3.12 + NumPy 2.3.5/SciPy 1.17.0: 44 tests discovered, 43 passed, 1 optional PyTorch test skipped (not installed). Existing CUDA checks remain separate.

## Aggregation-only resource diagnostic

Synthetic 48×48×768 float32 tile, deterministic seed 22; same memory-mapped source reused at distinct origins to isolate normalization and output accumulation (not real imagery). Stride 32, final edge included, fixed small synthetic field, taper enabled. Each arm ran in a separate Linux process, OPENBLAS_NUM_THREADS=1/OMP_NUM_THREADS=1. Measured `ru_maxrss` (MiB, total process peak including baseline), elapsed wall-clock in aggregation and common checks, excluding data creation, encoding, calibration, output disk writes and any model. Each arm computes the same output and checksum without retaining stripe outputs. No claim about real imagery, distinct input file RSS, model speed or compressed-output time.

| Token canvas | Tiles | Dense peak (MiB) | Striped 16-row peak (MiB) | Dense s | Striped s | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| 96×96 | 9 | 464.68 | 111.26 | 0.910 | 0.345 | 9,216 |
| 192×192 | 36 | 1,679.86 | 174.36 | 5.252 | 1.540 | 36,864 |
| 312×312 | 100 | 4,484.30 | 241.77 | 14.977 | 4.525 | 97,344 |

At 312², the dense path used ~18.5× the process peak memory; the striped path used ~94.6% less, and aggregation-only elapsed time was ~3.31× faster in this synthetic setup. All covered squared norms differed from 1 by at most 1.34e-15. Dense vs striped checksums respectively: 323.395288276118 / 323.3952882761179; 1020.9983085386239 / 1020.9983085386236; 2448.1238790740344 / 2448.1238790740344. Exact small-array parity, not a checksum alone, is the algorithm regression test.

Reproduce on Linux from source:
```bash
for s in 96 192 312; do
  for m in dense striped; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.benchmark_striped_memory --size "$s" --mode "$m" --stripe 16
  done
done
```

This is an engineering optimization of the existing blending rule, not an additional scientific improvement. Real known-origin stitching utility still requires the separate downstream gate in [ROADMAP](../ROADMAP.md).
