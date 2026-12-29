# VisualDebias · Spatial Visual Feature Engine

[![CPU package verification](https://github.com/AdeBryant/visual-debias/actions/workflows/ci.yml/badge.svg)](https://github.com/AdeBryant/visual-debias/actions/workflows/ci.yml)

**v0.6.0rc1 research release candidate · Apache-2.0** | [中文说明](docs/README_zh.md) | [Contributing](CONTRIBUTING.md)

Large images can contain millions of visual tokens. Persisting them as dense FP16/FP32 tensors makes repeated local processing expensive. VisualDebias helps developers calibrate tiled embeddings when appropriate, store feature grids compactly, and retrieve only the rows or regions needed by downstream code. It works with **precomputed visual features**, not a new image encoder or a universal vision debiasing model.

## Choose the representation for your task

| Component | Appropriate use | What it guarantees and does not |
|---|---|---|
| Overlap position field | Aligned overlapping tiles from a frozen encoder; narrow-overlap matching | Model/geometry-aware calibration, not blind registration or universal segmentation improvement. |
| SpatialPQ | Unit-normalized visual embeddings, ROI and compressed-domain similarity search | Lossy reconstruction and certified compressed-domain ranking; not original-feature exactness. |
| RawFeatureArray | Raw model activations, sparse spatial grids, optional native coordinates | Group-affine INT4/8 (conventional quantization), exact stored masks/coordinates, bounded reconstructed access. No implicit normalization; downstream fidelity must be evaluated. |
| Array / device interfaces | NumPy, Xarray/Dask, row-batched downstream PyTorch, Faiss bridges | Existing application code can consume decoded feature data; not a drop-in replacement for every cache or a general vector database. |

Data flow: user encoder → optional position calibration → chosen immutable feature store → ROI, bounded rows or feature-space search → existing application. Raw and normalized representations are not interchangeable.

## Install from source

Python 3.10+; NumPy core, optional SciPy fit, optional array/torch dependencies.

```bash
git clone https://github.com/AdeBryant/visual-debias.git
cd visual-debias
python -m pip install ".[tiles,arrays]"
python examples/raw_feature_quickstart.py --arrays
visual-debias --help
visual-debias-pq --help
```

For GPU row ingestion, use a compatible existing PyTorch installation or install the optional `gpu` extra for your supported platform. `python examples/raw_feature_quickstart.py --torch-device cuda` exercises the real device without weights; use `cpu` for CPU torch. No automatic model downloads. Obtain encoder weights and data under their original terms.

## Minimal raw / sparse feature path

```python
import numpy as np
from visual_debias import write_raw_features, open_feature_array

# Replace this synthetic HWC array with your existing model output.
features = np.random.default_rng(42).normal(size=(64,48,129)).astype("float32")
valid = np.ones(features.shape[:2], dtype=bool)
valid[12:22, 8:20] = False
write_raw_features("features.raw", features, bits=8, valid=valid)

with open_feature_array("features.raw") as store:
    roi = store[10:25, 5:25]
    mask = store.valid_roi(10, 5, 25, 25)
    for batch in store.iter_rows(chunk_rows=256):
        # batch.coordinates: (y,x); batch.values: decoded NumPy float32 rows
        pass
    result = store.search(features[1,1], k=5, metric="cosine")
    print(result.coordinates)
```

To ingest raw rows directly on a torch device:
```python
with open_feature_array("features.raw") as store:
    for batch in store.iter_torch_rows(device="cuda", chunk_rows=4096):
        tensor = batch.values  # torch.float32, raw magnitude retained
```

For lazy grid access with optional array dependencies:
```python
import xarray as xr
with xr.open_dataset("features.raw", engine="rawfeature", chunks="auto") as ds:
    tile = ds.embedding.isel(y=slice(10,25), x=slice(5,25)).compute()
```

[Raw feature API and format](docs/raw_feature.md) · [Normalized SpatialPQ](docs/spatial_pq.md) · [Xarray/Dask integration](docs/array_integration.md) · [Device rows](docs/phase12_device_rows.md) · [Faiss example](docs/phase10_anomalydino.md).

For normalized features, run `python -m scripts.demo_spatial_pq --output pq_demo` and `visual-debias-pq inspect pq_demo/index`. For position-field calibration, run `python -m visual_debias.tile_demo` and see the [tile API](docs/tile_api.md), [frozen benchmark reproduction](docs/reproduce_tile_benchmark.md) and [original workflow](docs/assets/workflow.svg).

## Measured application and resource evidence

These are fixed experimental results, not universal performance guarantees. Each row links the protocol, competing baselines and negative findings.

| Actual workload | Main measured outcome | Important limitation |
|---|---|---|
| Narrow-overlap aerial DINOv3-B | 65.68% exact matches vs 61.10% matched-energy position mean, 10 official independent images | No confirmed segmentation/registration benefit; wider overlap and larger candidate pools can fail. [Report](docs/tile_confirmatory_results_2026-12-25.md) |
| Three independent ~9K DINOv2 maps, normalized SpatialPQ | 1.32M tokens, 12.96× smaller than FP16 NPY; exact compressed-domain collection results | Relative timing depends on range overhead and cache; no original-vector exactness. [Phase 6](docs/adaptive_search.md) |
| μSAM v1.9.2 (SAM1 ViT-B), Slideflow raw feature caches | μSAM storage −37.12% vs FP16 Zarr, median paired mask IoU 99.91%; WSI original neighbor recall 97.42%, storage −42.75% | Headless μSAM1 replay, μSAM2 not tested; rare mask disagreement, full scans slower, clinical performance not established. [Phase 8](docs/phase8_validation.md) |
| Actual WACV AnomalyDINO, 64-image VisA PCB1 subset | INT4 bank −69.43% vs FP16 Zarr, image AUROC 94.14→94.24% | Online latency did not improve; false-positive/negative counts shifted. [Phase 10](docs/phase10_anomalydino.md) |
| Four previously evaluated real DINOv3-S maps (1.36M tokens) | INT8 −42.38% bytes vs FP16 Zarr, 98.44% original Top-10 recall | INT4 original recall 70.63% failed gate; Zarr/KNN and Faiss SQ8 can be preferable. [Phase 11](docs/phase11_scale.md) |
| Ten-million physical **synthetic/repeated** rows | 7.081GB Zarr→4.080GB INT8; same-code rankings matched across chunk sizes | Not independent images; Zarr scan was faster and lower-memory. [Phase 11](docs/phase11_scale.md) |
| Real raw row ingestion, RTX4080 SUPER | INT8 CPU decode→GPU + B32 2.549s→direct device decode .757s; 149 real stores elementwise reconstructed parity | 3 paired runs; higher allocated GPU memory, FP16 NPY GPU can be faster. [Phase 12](docs/phase12_device_rows.md) |
| Synthetic raw row ingestion, MetaX C550 (25% compute slice) | 8 correctness cases passed; 262,144×384 warm feature rows, INT4 4.54×, INT8 3.59× faster vs CPU decode→upload | Same device and code space, five paired runs; higher peak allocated memory. Not real-model or cross-vendor speed. [MetaX validation](docs/metax_c550_validation.md) |

What did not work: [adaptive semantic/quality tradeoff routes and historical evidence](docs/third_party_probes.md), [original exact refinement](docs/phase9_exact_refinement.md), [broader model/strong controls](docs/comprehensive_validation.md). See the [historical detailed README](https://github.com/AdeBryant/visual-debias/blob/668900949b100cdcd79c4574753600adad939911/README.md) for earlier research and experiments.

## Where it fits

Useful candidates include repeated processing of remote-sensing feature mosaics, native microscopy segmentation caches, pathology tile/coordinate features and industrial reference banks. Raw arrays preserve geometry and amplitude, while SpatialPQ prioritizes normalized embedding storage. Full-resident raw matrices or mature compressed vector indexes can be the better choice for pure vector search. The package has been exercised with real upstream model/application workflows but **no independent third-party adoption, clinical deployment or production object-store speed is claimed. A specific MetaX C550 fractional configuration was verified; broad domestic accelerator support is not established**.

## Tests and reproducibility

```bash
python -m unittest discover -s tests -v
python -m visual_debias.tile_demo
python -m scripts.demo_spatial_pq --output pq_demo
python -m scripts.benchmark_spatial_pq --index pq_demo/index --queries pq_demo/queries.npy --output pq_demo/benchmark.json
```

The synthetic examples need no external model weights. For real benchmarks, use the pinned sources, local cache layouts and manifests described in the linked reports. No third-party raw feature banks or model weights are distributed. [Release readiness](docs/release_readiness_v0.6rc1.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Apache-2.0 license](LICENSE).

Contributions: open a minimal reproducible issue or propose a focused adapter with tests and explicit fidelity/latency boundaries. Benchmarks should preserve held-out data, actual storage bytes, competing baselines and failed cases. 
