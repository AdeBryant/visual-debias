# Overlap field API and CLI

Coordinates are **patch index rows/columns**, not latitude, longitude or unregistered image offsets. Tile inputs must have the same encoder, checkpoint, preprocessing, tile shape and channels; grids must refer to the same known coordinate canvas per scene. To register two unaligned images use a separate geometric registration method first. Fields are not universally transferable across models or resolutions. For calibration with regular strides, connected components are identifiable only up to each component's vector constant; this implementation pins zero mean per component and reports sizes/residual. A staggered second layout or multiple origins may connect components; it requires calibration-only encoder time. No guarantees of arbitrary extrapolation or semantic preservation.

## Plan calibration geometry before encoding

A full field is not necessarily identifiable merely because there are overlaps.
Run the geometry-only preflight before extracting calibration features:

```python
from itertools import product
from visual_debias.calibration_geometry import GridScene, plan_grid

# No feature arrays, encoder weights, or labels are needed.
layouts = tuple(product((0, 23, 45), repeat=2))
report = plan_grid((48, 48), [GridScene("calibration", (93, 93), layouts)])
print(report["components"], report["isolated_positions"],
      report["ready_for_calibration"])  # 1 0 True, unmasked example
```

A JSON manifest can omit all feature paths; it only requires the tile dimensions
and scene IDs/canvas/origins (same manifest shape as the feature CLI). Optional
`valid` paths point to a boolean canvas NPY and match calibration mask semantics:

```json
{"tile_shape":[48,48],"scenes":[
  {"id":"plan","canvas_shape":[93,93],"tiles":[
    {"origin":[0,0]},{"origin":[0,45]},{"origin":[45,0]},{"origin":[45,45]}
  ]}
]}
```

```bash
visual-debias plan-grid --manifest geometry.json --output plan.json --require-connected
# Existing feature manifest also works, without reading any feature arrays.
# Or inspect actual image dimensions + adapter's padding/grid before model load:
python -m scripts.extract_dino_tiles --images /path/to/calibration.tif --tile 768 --stride 400 --plan-only --output candidate_plan.json
```

`plan-grid` reports all local positions, connected components, isolated
positions, min/max component sizes and valid overlap counts. With
`--require-connected`, the report is written then exit status 2 returned if
the global graph is disconnected or any calibration scene has zero valid
overlaps. A disconnected field can still be intentionally fitted under the
componentwise gauge using the existing API; the optional check does not change
it. The image adapter's `--plan-only` reads dimensions and constructs the
same valid mask as extraction; it requires only the optional Pillow dependency,
not a checkpoint, source repository, or torch. Its JSON is a status report, not an
embedding manifest. Check `ready_for_calibration` before normal extraction.

Exact unmasked geometry, 48×48 local tokens and 93×93 canvas:

| Layout (origins) | Crops | Components | Isolated positions | Largest component |
|---|---:|---:|---:|---:|
| D: {0,45}² | 4 | 2,025 | 1,764 | 4 |
| A: {0,24,45}² | 9 | 9 | 0 | 256 |
| B: {0,23,45}² | 9 | 1 | 0 | 2,304 |
| A ∪ B | 14 | 1 | 0 | 2,304 |
| (0,0),(0,1),(1,0) | 3 | 1 | 0 | 2,304 |

D is valid for *applying* an independently calibrated field; it is not adequate
for estimating one global field. The jittered three-crop recipe establishes
connectivity only. It is not a proven quality or minimum-cost calibration.
For 1500×1500 source imagery, the adapter pads to 94×94 tokens and excludes
the last incomplete row/column; stride 384px then has four components, 368px
has 529, 400px has one in the tested geometry. These are examples, not universal
stride recommendations. The optional explicit `--native-crop HEIGHT WIDTH` (both patch-aligned, top-left native pixels, no resampling) changes the geometry in both plan and real extraction. Use `--native-crop 1488 1488 --tile 768 --stride 368` on suitable 1500px images to reproduce the B geometry. Optional `--valid-masks MASK1.npy MASK2.npy ...` must have exactly one boolean mask per input matching the final token canvas; it is intersected with geometric validity, never enables partial tokens. The [actual CLI workflow](native_crop_recipe_2026-12-25.md) uses dataset-specific masks, and reproduces the prior field RMS and connected support. No automatic selection. Changing dimensions or masks can change connectivity.
Even one component is not proof of good conditioning or independent retrieval
benefit. Do not replace the validated A∪B calibration solely on this basis.
The preflight uses linear-in-grid union-find plus one overlap at a time;
measured solver component counts, valid pair counts and observations agree
on masked regression fixtures.

## Apply a calibrated field

The following two-tile snippet demonstrates API shape, not a sufficient connected calibration layout.

```python
from visual_debias.tile_api import FeatureScene, TileCalibrator, PositionField, audit_scene, apply_scene, mosaic_scene

# feature arrays are HxWxC or flattened; tile origins are (row, col)
train = FeatureScene("calibration-a", (48,72), (48,48),
                     {(0,0): features_a, (0,24): features_b})
calibrator = TileCalibrator("encoder/checkpoint/preprocessing", (48,48))
calibrator.add(train)  # repeat with separate calibration scenes
field = calibrator.fit()
field.save("position-field.npz")  # exclusive create, no overwrite
loaded = PositionField.load("position-field.npz")
result = audit_scene(independent_scene, loaded,
                     encoder_id="encoder/checkpoint/preprocessing",
                     strength=1., retrieval_queries=32)
corrected = apply_scene(independent_scene, loaded,
                        encoder_id="encoder/checkpoint/preprocessing",
                        strength=0.5)
dense, valid = mosaic_scene(corrected, taper=True)
```

Functions:
- `FeatureScene.validated()`: validates placement, feature dimensions/channel count and boolean mask; normalizes only valid token vectors. Invalid values represented as zeros only where the mask is false.
- `TileCalibrator.add`: accumulates matched differences for actual co-registered overlaps, binned by relative tile shift. Spatial neighbor lookup uses origin buckets, avoids enumerating all non-overlap tile pairs. `fit` uses SciPy sparse graph solve, weighted by valid observations; learning uses no class labels.
- `PositionField.apply`: exact encoder ID and grid/channel match, strength finite within [0,1], zero-norm guard. Apply is NumPy-only. Save/load archive with numeric field and JSON metadata, pickle disabled.
- `audit_scene`: raw/corrected cosine drift and optional deterministic full valid target-tile retrieval per directed overlap with known match used only for evaluation. Matching in audit is a diagnostic, not image registration. Duplicate spatial queries are not IID. Calibration scene IDs rejected by default.
- `mosaic_scene`: raw uniform or strictly-positive half-sample sine-squared taper. Returns dense feature array and explicit covered boolean mask; zero values outside coverage. No hidden extrapolation.
- `visual_debias.striped_mosaic.iter_mosaic_stripes`: bounded feature-canvas working memory, optional fused field application, original tile taper, explicit coverage, yields row offset/features/coverage. `write_striped_mosaic` serially writes two NPY arrays and completion metadata in a new directory. CLI `stitch --stripe-rows N --output DIR`; see [measurement and limitations](striped_mosaic_2026-12-25.md).
- CLI paths in input manifests must name `.npy` arrays inside the manifest directory. `calibrate`, `audit`, `stitch` and `apply` fail rather than overwrite outputs. A field from different preprocessing/weights must be recalibrated.
- Optional DINOv3 adapter takes explicit local image list, checkpoint with known SHA256, local official repository and source revision. Input is native RGB, pad to complete patches/tile sizes, mark partial or out-of-image outer patches invalid. The manifest includes original pixel dimensions. Use exactly the same tile size and encoder ID for calibration and inference. A single tile has no overlap; it can be corrected with an existing calibrated field, not fitted alone.
- For many very large scenes stream them through Python `add` to avoid retaining all tile arrays. For CLI, manifest arrays are memory-mapped and loaded one scene at a time; normalization creates per-scene arrays and graph edge buffers. Memory scales with the largest scene and observed relative shifts. Benchmark-specific code is not fully optimized for production distributed tiling.

## Known limitations
The field fits appearance-plus-context differences approximately. Same pixels across crops can legitimately have different semantics due to visible context. Do not use exact overlap agreement as sole evidence of correctness; compare downstream quality. Image-domain transfer, partial/open grid extrapolation and single-image calibration scope must be measured; unsupported grid positions have no estimated offsets. No third-party model or data in code package.

## Optional GPU-resident application

Install `.[gpu]` with your appropriate PyTorch build (separately manage CUDA). The same fitted field can be applied directly to a tensor already on its device, including float16/BF16 input normalized in float32; output is float32. Guarded inference, model identity and explicit mask checks retained.

```python
from visual_debias.torch_adapter import TorchPositionField
resident = TorchPositionField(field, device="cuda")
corrected_tensor = resident.apply(tile_tensor, encoder_id=field.encoder_id, strength=1.0)
```

Local CUDA parity maximum absolute difference vs NumPy 8.68e-8 on real 48×48×768 DINOv3-B features. RTX4080 SUPER, 5 warmups +30 synchronized repeats: raw normalization median .068ms, field application median .676ms (P90 1.238ms), includes guards and preloaded arrays only; excludes transfer, disk, model. Field at float32 about 6.75 MiB. No claim of full system speedup.
