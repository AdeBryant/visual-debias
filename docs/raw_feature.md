# Raw feature arrays (v0.6 candidate)

A raw-feature store is an optional alternative to the unit-normalized `SpatialPQArray`: it retains raw feature amplitude and native geometric validity. This is a lossy, immutable, local memory-mapped array backend; the group-affine INT4/INT8 codec is conventional, not a new quantization algorithm. The innovation target is a usable feature-storage interface with bounded access and experimentally measured trade-offs. Choose the codec and bit width using downstream calibration, not the assumption that all embeddings can be normalized.

```python
import numpy as np
from visual_debias import write_raw_features, open_feature_array

# H x W x C features returned by your own encoder; any positive C.
features = np.random.default_rng(42).normal(size=(128, 96, 257)).astype(np.float32)
valid = np.ones(features.shape[:2], dtype=bool)
valid[12:32, 9:20] = False   # e.g. sparse tissue or nodata regions
write_raw_features("features.raw", features, bits=8, valid=valid,
                   metadata={"model": "my-encoder"})
with open_feature_array("features.raw") as a:
    print(a.shape, a.representation, a.storage_bytes)
    patch = a[20:36, 10:26]    # lazy local ROI, float32 output
    mask = a.valid_roi(20, 10, 36, 26)
    result = a.search(features[0, 0], k=10, metric="cosine")
    print(result.coordinates, result.scores)
```

The writer does not overwrite an existing path. It writes to an adjacent staging directory and renames only after all data, manifest and component SHA-256 digests are written. A failed write leaves the staging directory for diagnosis. The input must be a finite floating HWC array at valid positions within FP16 range; an all-invalid grid is rejected. The last channel group is padded by repeating its last channel. Optional numeric `coordinates=H×W×2` stores exact native centers for valid cells, returned by `coordinates_roi(y0,x0,y1,x1)` together with its mask. Invalid cells are reconstructed as zero; valid zero vectors are not treated as invalid.

Fixed 64-channel affine groups store packed unsigned INT4 or INT8 codes plus FP16 offsets and scales. The dense layout uses implicit row indices. The sparse layout stores only valid feature rows, plus explicit grid and coordinate mappings. Reads are local contiguous/gathered slices of immutable mapped arrays; verification hashes the files by default. Disable verification only for a trusted unchanged store, and include checksum/opening overhead whenever benchmarking a cold-open workflow.

```bash
pip install ".[arrays]"
```

From the repository checkout, install the optional array dependencies as above. The Xarray engine is `rawfeature` (as distinct from the existing `spatialpq` engine):

```python
import xarray as xr
with xr.open_dataset("features.raw", engine="rawfeature", chunks="auto") as ds:
    tile = ds.embedding.isel(y=slice(8, 24), x=slice(8, 24)).compute()
    mask = ds.valid.isel(y=slice(8, 24), x=slice(8, 24)).compute()
```

The factory `open_feature_array()` detects the raw-feature manifest; it otherwise uses the existing SpatialPQ array. It makes no implicit conversion between raw and unit-normalized vectors. Both expose shape, NumPy basic slicing, Dask access and representation labels. The raw file/NumPy API is local-file based; the optional `iter_torch_rows` below decodes packed data on a PyTorch device. It is not a custom fused accelerator inference kernel, remote object-store reader, or drop-in cache for every model. `search` is an exact bounded-memory scan in **reconstructed-feature space** (cosine; or negative squared distance for `metric="l2"`). It excludes invalid cells and orders ties by native row index. It does not promise exact original-neighbor results, or outperform a resident raw matrix.

See [Phase 8 validation](phase8_validation.md) for the measured decoder and whole-slide workload results, strong same-code Zarr controls, and failure cases. Use INT8 for sensitive raw decoder activations unless a held-out task gate validates lower precision; INT4 is an option for tolerant retrieval/features, not a universal default.

## Bounded rows on a PyTorch device

```python
with open_feature_array("features.raw") as a:
    for batch in a.iter_torch_rows(device="cuda", chunk_rows=4096):
        features = batch.values  # FP32 torch tensor; reconstructed raw values
        xy = batch.coordinates   # owned CPU NumPy (y,x), sparse valid rows only
```

`device="cpu"` is supported with installed PyTorch. Torch import is optional and lazy. No normalization, change of store representation, exact original feature promise, or implicit transfer of coordinates to the device. Batch tensors retain their values after the file closes; continuing iteration after close fails. Default digest verification is retained. Device-side reconstruction matched the CPU representation bitwise in actual tests on RTX, but does not establish MetaX or other hardware compatibility. See [Phase 12](phase12_device_rows.md), including GPU memory/latency tradeoffs.
