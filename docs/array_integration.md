# Use SpatialPQ as a standard array backend

For downstream visual analytics that already operate on unit-normalized dense
feature maps (H × W × C): the existing classifier, similarity or visualization
code can operate on a lazy feature array instead of learning the internal
codec/file format. The reconstruction is **lossy and unit-normalized**, never
a transparent substitute for unnormalized activations (e.g. SAM decoder
embeddings), RGB pixels, or any lossless storage format.

## Install and open

From source: `python -m pip install ".[arrays]"` (optional dependencies:
Xarray + Dask). Core SpatialPQ continues to work without either package.

Create an index using disjoint calibration maps as in [SpatialPQ](spatial_pq.md).
After installation, Xarray discovers the third-party backend by the entry
point. No patch to Xarray or Dask is needed.

```python
import xarray as xr

with xr.open_dataset("scene_index", engine="spatialpq",
                     chunks={"y": 64, "x": 64}) as ds:
    # Nothing reconstructs the full dense scene at open.
    patch = ds.embedding.isel(y=slice(100,132), x=slice(100,132)).compute()
    # Normalized embeddings can support a downstream similarity operation.
    # Query must match the feature extractor and representation.
    # similarity = (ds.embedding * query).sum("feature")
```

Coordinates y/x are **native feature-token indices** rather than latitude and
longitude or input image pixels. Dask uses aligned spatial chunks with the
entire channel dimension; 64–128 token chunks are a useful starting point
for larger workloads. Channel slicing still decodes the feature vectors;
there is no separately stored channel-chunk format.

For a shared-dictionary collection:

```python
with xr.open_dataset("collection", engine="spatialpq",
                     backend_kwargs={"scene":"a"}, chunks={"y":64,"x":64}) as ds:
    print(ds.embedding.isel(y=slice(2,16), x=slice(2,16)).compute())
```

For a plain array protocol or Dask without Xarray:

```python
from visual_debias import SpatialPQArray
with SpatialPQArray("scene_index") as feature:
    assert feature.ndim == 3
    roi = feature[8:24, 20:44, :]
    lazy = feature.as_dask(chunks=(64,64,feature.shape[2]))
    partial = lazy[:8,:8].compute()
```

Basic integer/slice/ellipsis indexing, including negative strides and empty
selections, is supported. Fancy indexing through Xarray's standard adapter
may first decode its bounding region. Do not use a huge sparse fancy selection
as a small ROI. Plain array advanced indexing, writes, remote stores,
distributed filesystems and arbitrary model raw-feature equivalence are not
supported. Compute tasks inside the lifetime of the context manager. A
serialized reader reopens and validates the immutable local index on the
receiving process; this is not proof of deployment on a distributed cluster.

The normal index open performs a full integrity verification and anchor/norm
validation, so first-open cost is separate from warm ROI timing. ROI-only
opening avoids three full-scene int64 ordering tables and computes block-major
addresses directly. It does not avoid the initial integrity scan or promise
constant memory in all phases. Use `SpatialPQIndex.open` (search-enabled) to
perform certified compressed-domain retrieval; an ROI-only reader deliberately
rejects search. Do not disable checksum validation for untrusted data.

## Reusable downstream benchmark

Use `python -m pip install ".[array-benchmark]"`. From the source checkout:

```bash
python -m scripts.benchmark_array_backend \
  --train train_features.npy train_token_labels.npy \
  --test test_features.npy test_token_labels.npy \
  --rank 96 --block-size 16 --chunk 64 --output array_benchmark
```

Repeat the `--train` and `--test` pairs for scene-disjoint maps. Input HWC
floating features must come from the same feature extractor and already be
unit normalized, and labels must be native-token HW integer arrays. The fixed
scikit-learn logistic head is fit on training labels only. The same Xarray/Dask
classifier workflow operates on the raw NPY mmap, lossless compressed Zarr
(Zstd), and SpatialPQ caches. This compares real persisted bytes (including
dictionary and metadata), first open, ROI median/p95, full cached-feature
classification time, semantic quality and agreement to NPY. It excludes model
encoder time, does not measure physical disk bytes, and is not an ANN speed
benchmark. The script does not fetch external datasets and refuses existing
output paths. Test maps and labels should be held out before configuration
selection; the script can check distinct file names but not guarantee geographic
or source independence. No external model weights or datasets are bundled.

The optional integration tests execute the actual Dask and Xarray libraries
without model weights; see the package CI. An independent user or third-party
maintainer is not implied by a passing integration test.

## Real integration pilot: independent DINOv2 feature maps

This is a **cache-reuse integration pilot**, not a new vision-model
segmentation benchmark or a claim about downstream production adoption.
Actual Xarray 2025.6.1, Dask 2025.5.1, Zarr 3.0.8, sklearn 1.8.0,
NumPy 2.3.5; CPU PyTorch 2.6.0, transformers 4.51.3. CPU-only execution on a
Linux worker; two BLAS/OMP threads for the downstream benchmark.
[LandCover.ai v1](https://landcover.ai.linuxpolska.com/) (CC BY-NC-SA 4.0);
[DINOv2-S](https://huggingface.co/facebook/dinov2-small/tree/8c0210022ead0e9012784aecff426ff6613bf835)
(Apache-2.0). No source imagery, labels, fitted codebooks, pretrained weights
or feature arrays are distributed here.

Before image/label access, four source files were selected from distinct
coarse sheet prefixes not used in the previous fifteen phase-3 scenes:
smallest compressed image entries from distinct eligible prefixes. First two
were frozen as training/calibration and last two held out; no substitutions
based on label content. Their full-source geo extents are disjoint. Each
source is ~9K; the pilot uses the **fixed central 2688×2688 crop** only
(192×192×384 FP16 native token features), not the full source.

| Role | Source stem | Native crop xyxy |
|---|---|---|
| train | N-33-130-A-d-3-3 | 3047,3427,5735,6115 |
| train | N-34-106-A-c-1-3 | 3054,3493,5742,6181 |
| test | M-34-65-D-d-4-1 | 3221,3374,5909,6062 |
| test | M-34-51-C-b-2-1 | 3101,3300,5789,5988 |

Frozen backbone revision 8c0210022ead0e9012784aecff426ff6613bf835,
model.safetensors SHA256
`ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`.
Use `scripts.extract_dinov2_array_features`: no resampling, non-overlapping
224px tiles, ImageNet normalization, final patch tokens (14px), unit
normalization and FP16 storage; majority native patch labels. Train-only
logistic head, up to 1,500 pixels per class per training crop, seed 20261227.
The two train crops had no building tokens (class 1). Keep that class as
zero-IoU if it appears in the test crop; no test-label-based model adjustment.
Use rank96/block16, 256 centroids, 3,000 samples/map, 8 Lloyd iterations;
same 64×64×384 Dask chunk access, 20 fixed 32×32-token ROIs per scene,
synchronous same classifier across all backends. Scene-macro average and actual
sum of two independent persisted caches, including a separate dictionary in
each SpatialPQ index.

| Read provider | Total storage | Accuracy | mIoU | Median warm ROI (mean of scene medians) | Full cached classifier (mean) |
|---|---:|---:|---:|---:|---:|
| NPY FP16 | 56,623,360 B | 96.365% | 46.955% | 2.801 ms | 83.526 ms |
| Zarr FP16, Zstd level 3 | 52,135,578 B | 96.365% | 46.955% | 14.460 ms | 150.316 ms |
| SpatialPQ | 4,845,152 B | 96.236% | 46.881% | 8.601 ms | 235.277 ms |

Actual compression **11.69× vs NPY, 10.76× vs Zarr**; mIoU −0.075 pp and
accuracy −0.129 pp relative to the NPY baseline, 99.15% prediction agreement,
mean ROI cosine to original FP16 0.9651. Zarr exact prediction parity verified.
SpatialPQ warm ROI was 40.5% faster than this particular Zarr control, but
**slower than NPY**, and full cached-feature classification was slower than
both. Mean initial open (including integrity scan for SpatialPQ) was
2.10/4.69/9.71 ms for NPY/Zarr/SpatialPQ. This is a real size/quality/ROI
trade-off with a lossy codec versus two lossless controls; no claim about
all compression levels, physical disk I/O, actual peak RAM or all workloads.
The theoretical decoded float32 chunk size is 6 MiB, not a measured memory
peak; the ROI-only reader avoids allocating the full-scene index coordinate
arrays. A two-scene pilot with rare/unseen-class limitations is not evidence
of universal superiority or general-purpose high-precision segmentation.
Encoder runtime and calibration/index construction are excluded from cache
reuse timings. Train-only codec fit took 1.81 s and the two SpatialPQ
encodes 1.54/1.55 s. Mean Zarr encoding was ~0.23 s. No re-tuning on test crops.

Reproduce by extracting the four local authorized images and masks using
`python -m scripts.extract_dinov2_array_features --weights <local_model_dir> --image <source.tif> --mask <mask.tif> --output <feature.npy>`
then pass the resulting pairs to the above benchmark with the frozen parameters.
The [original aggregate benchmark summary](benchmarks/array-integration-dinov2-v1.json) SHA256 is
`4e7d454d3a8d955511bc4ba966e6711a7dbfd8862b34149fd1c31956146b47e9`.
