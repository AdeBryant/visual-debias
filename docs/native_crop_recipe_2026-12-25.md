# Native-crop narrow-overlap workflow (DINOv3-B)

This is a **user-chosen, validated geometry recipe**, not an automatic model/layout policy. The independently tested B9 field at 3-token overlap was useful for paired exact-content retrieval and reduced calibration encoder+fit time. [Resource experiment and wide-overlap failure](calibration_resource_replication_results_2026-12-25.md). It is not a claim of improved downstream segmentation, geometric registration, or arbitrary overlap.

## Why explicit crop and masks?

For a 1500×1500 source, the default adapter pads to 94×94 tokens; stride 368 px then gives a disconnected 529-component calibration graph. Choosing the **top-left 1488×1488 native-pixel region**, no resize, yields a 93×93 token canvas and exact calibration origins {0,23,45}² (tile 768 px, stride 368 px). An optional explicit validity mask in the cropped/padded token grid is combined with the adapter's geometric validity (logical AND). Masks can only exclude cells; incomplete edge pixels cannot be made valid. Both preflight and extraction share the geometry function. Source dimensions, crop [top,left,height,width], mask presence and tile origins are recorded. The original file's scene identity and the encoder/preprocessing ID are preserved across crop changes. Reusing or renaming the same source is not a genuinely independent scene.

## Reproduce the engineering workflow

From the repo root, authorized local copies of the three Massachusetts Buildings RGB training images and official DINOv3-B checkpoint/source are needed separately; the repo contains no images, masks or weights. See [data and checkpoint provenance](reproduce_tile_benchmark.md) and [upstream terms](../THIRD_PARTY.md). The following bash example writes local masks matching the **dataset-specific** missing-white-patch convention used in the experiment. Do not infer that white pixels are invalid in ordinary images. For another application provide its true valid mask or omit the mask option.

```bash
export ROOT=/path/to/mass-buildings
export DINO=/path/to/dinov3
export WEIGHTS=/path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
python - <<'PY'
from pathlib import Path
import os
import numpy as np
from PIL import Image
root = Path(os.environ["ROOT"])
ids = ["train_sat_22678915_15", "train_sat_23278885_15",
       "train_sat_23878915_15", "valid_sat_22978945_15"]
for id in ids:
    with Image.open(root / (id + ".tiff")) as im:
        rgb = np.asarray(im.convert("RGB"))[:1488, :1488]
    assert rgb.shape == (1488, 1488, 3)
    valid = ((rgb == 255).all(2).reshape(93,16,93,16).mean((1,3)) < .99)
    with Path(id + "_valid.npy").open("xb") as f:
        np.save(f, valid, allow_pickle=False)
PY
images=("$ROOT/train_sat_22678915_15.tiff" "$ROOT/train_sat_23278885_15.tiff" "$ROOT/train_sat_23878915_15.tiff")
masks=(train_sat_22678915_15_valid.npy train_sat_23278885_15_valid.npy train_sat_23878915_15_valid.npy)
python -m scripts.extract_dino_tiles --images "${images[@]}" --valid-masks "${masks[@]}" \
  --native-crop 1488 1488 --tile 768 --stride 368 --plan-only --output calibration_plan.json
# Inspect ready_for_calibration, components, origins, valid_tokens before encoding.
python -m scripts.extract_dino_tiles --images "${images[@]}" --valid-masks "${masks[@]}" \
  --native-crop 1488 1488 --tile 768 --stride 368 --backbone base --weights "$WEIGHTS" \
  --dinov3-repo "$DINO" --source-revision 6876159a11b4df116f30f667f8c9888617df0751 --device cuda --output calibration_tiles
visual-debias calibrate --manifest calibration_tiles/manifest.json --output position-field.npz

# Previously seen validation image, engineering demonstration only:
python -m scripts.extract_dino_tiles --images "$ROOT/valid_sat_22978945_15.tiff" \
  --valid-masks valid_sat_22978945_15_valid.npy --native-crop 1488 1488 --tile 768 --stride 720 \
  --backbone base --weights "$WEIGHTS" --dinov3-repo "$DINO" \
  --source-revision 6876159a11b4df116f30f667f8c9888617df0751 --device cuda --output demo_tiles
visual-debias audit --manifest demo_tiles/manifest.json --field position-field.npz --retrieval-queries 128 --output demo_audit.json
visual-debias stitch --manifest demo_tiles/manifest.json --field position-field.npz --taper --stripe-rows 16 --output demo_mosaic
```

The validation inference origin set is {0,45}², 3-token overlap. The calibration field identity depends on the checkpoint/preprocessing/tile scale, not source dimensions, crop or stride. Other grids must not be claimed effective just because application is technically allowed. Use a fresh output directory/files, inspect the masks and explicit plan, and keep calibration and evaluation sources disjoint.

## Verified through real CLI (Windows, 2026-12-25)

The three input train hashes match the previously frozen experiment manifest, the exact 27 crops and explicit masks were used. All 56 local tests passed (including PyTorch and the new adapter tests). The adapter writes 27 feature arrays with confirmed grid geometry and masks. Geometry preflight and actual calibrator agree exactly:

| Quantity | Observed |
|---|---:|
| Valid tokens per train canvas | 8649 / 7477 / 6644 |
| Graph components | 1 |
| Vertices | 2304 |
| Valid overlap pairs | 108 |
| Matched observations | 62231 |
| Field RMS (CLI) | 0.5312393256016353 |
| Field RMS (frozen research script) | 0.531239325837028 |
| Relative residual (CLI) | 0.18459790169094775 |

The RMS difference is about 2.35e−10, demonstrating engineering reproducibility of the chosen field, not a new independent accuracy result. Local field archive SHA-256 `4387ece629973601f7cbe2900a68882a393ba6e92e8ad0e90366c15b5bf07488` (archive may not byte-match across runs or platforms).

On the old **development** image, four native tiles, 1,060 directed queries: raw 0.38%, corrected 79.15% exact; cosine drift 0.314735→0.081120. These numbers are a smoke test using a seen scene and raw-only contrast, not an additional matched-control or independent benchmark. The output row-striped mosaic shape is 93×93×768, 8,649 covered tokens, all finite, no imputed uncovered positions. None of the imagery, learned feature arrays, fields, masks or model weights are uploaded.

The [frozen independent DVT comparison](dvt_independent_results_2026-12-25.md) did not meet the pre-specified +2 pp gain over the matched mean on another encoder family. Do not extrapolate the recipe to DINOv2 or wide overlap. Geometry connectivity is necessary, not evidence of correct downstream features.
