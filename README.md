# VisualDebias | 高分辨率视觉特征引擎

[![CPU package verification](https://github.com/AdeBryant/visual-debias/actions/workflows/ci.yml/badge.svg)](https://github.com/AdeBryant/visual-debias/actions/workflows/ci.yml)

**v0.5.0 research candidate · Apache-2.0.** The original v0.1 core is a lightweight, model-agnostic **overlap-calibrated additive position field** for frozen visual embeddings of large images. It operates on precomputed feature tiles and known patch-grid placements. Encoder weights and datasets are not bundled. [中文使用说明](docs/README_zh.md)


## New in v0.5.0: raw / sparse feature array backend

[RawFeatureArray](docs/raw_feature.md) complements normalized SpatialPQ with immutable group-affine INT4/INT8 **raw** visual features, exact valid-cell masks and optional physical coordinates. It supports memory-mapped ROI reads, NumPy/Xarray/Dask, and bounded exact reconstructed-space search. The [Phase 8 evaluation](docs/phase8_validation.md) reports real upstream μSAM and Slideflow workloads, same-code Zarr controls, rare decoder deviations, and the limits of both original-neighbor fidelity and retrieval speed. This is not a universal codec, and no external adoption is claimed.

## Common feature rows and real AnomalyDINO validation

Both raw and normalized immutable feature arrays expose `iter_rows` for bounded row-major decoded batches with grid coordinates, preserving sparse validity and each representation. A tested CPU Faiss example ingests a persisted bank without changing the upstream search. On an independent 64-image VisA PCB1 subset in the actual WACV AnomalyDINO detector, frozen INT4 stored 69.4% fewer bank bytes than FP16 Zarr with similar downstream quality; query latency was not improved, and false-positive/negative composition changed. [Phase 10 API, reproducibility, results and limits](docs/phase10_anomalydino.md). [Phase 9 exact-original refinement negative result](docs/phase9_exact_refinement.md).

## New in v0.4.0: adaptive access and collection search (CPU)

The same compressed format supports cost-based adaptive suffix range
coalescing, exact-in-code-space global top-k across a collection, and
budgeted batch suffix caching. On three independent full ~9K DINOv2
scenes (**1.32M real feature tokens**) the shared collection is 12.96×
smaller than FP16 NPY. Adaptive global search matches independent full
compressed-domain rankings, with median 313.49 vs 495.84 ms on the
local CPU test, but only a small improvement over independent certified
search. Controlled loopback HTTP tests and a one-request full-read
sensitivity comparison document when coalescing helps and when it does
not. [API, complete experiments and limitations](docs/adaptive_search.md).

## Third-party application feasibility (research-only)

[Headless μSAM and Slideflow probes](docs/third_party_probes.md) exercise two actual upstream application workflows and keep both development failures. μSAM raw SAM1 decoder activation compression missed paired mask and interaction latency gates. In Slideflow real 61K×53K / 65K×86K pathology slides, rank256 gave a storage/ROI trade-off but only ~47% recall of original neighbors; a stronger compressed FP16 Zarr control was only modestly larger. Neither passed its Phase 7 development gate; the reserved test sets stayed sealed at that stage. Phase 8 changed the representation and then evaluated frozen profiles independently. No upstream adoption is claimed.

## Independent broader validation

[Cross-family and workload report](docs/comprehensive_validation.md): 74 independent natural-image tests with DINOv2/CLIP, Faiss global PQ at matched rank and near-matched actual bytes, 592 exact compressed-domain queries, and two fresh full ~9K scenes. The same exact compressed index on those large maps returned 94.6% fewer suffix bytes and showed 35.4% lower cold-advised local query latency, while small-map selective search and full dense classification were slower. No claims of external adoption, original-FP16 exactness or universal acceleration.

## New in v0.3.0: use SpatialPQ through standard array ecosystems

SpatialPQ can now be read as a read-only lazy HWC array by **Xarray** and **Dask** without changing the application to a bespoke index API. An ROI-only reader computes block addresses without allocating three full-scene coordinate tables. This is explicitly a lossy *normalized embedding* cache, not a transparent replacement for arbitrary raw model activations or a lossless Zarr array.

```bash
python -m pip install ".[arrays]"
```
```python
import xarray as xr
with xr.open_dataset("scene_index", engine="spatialpq", chunks={"y":64, "x":64}) as ds:
    crop = ds.embedding.isel(y=slice(100,132), x=slice(100,132)).compute()
```

A collection can be opened with `backend_kwargs={"scene":"a"}`. [Integration API, examples, benchmark and limitations](docs/array_integration.md). This is a tested integration with the third-party libraries, not a claim that external maintainers or production users have adopted this project.

## New in v0.2.0: SpatialPQ feature storage (research candidate)

VisualDebias now includes an optional, model-agnostic spatial residual PQ index with block-addressable ROI decoding and certified compressed-domain search. It is complementary to the previous tiling/position calibration, not dependent on it. On five untouched ~4K–9K LandCover.ai images, the frozen research implementation stored DINOv3-B/S features at **16.24×/16.27×** FP16 compression and reduced actual local range-read bytes by **56.1%/63.1%** and query latency by **53.0%/60.2%** relative to the similarly implemented global PCA-PQ2 control. All 600 certified queries matched their own full compressed-domain top10. B passed the preregistered quality gate; **S missed macro-AP noninferiority by 1.54 pp relative to FP16**. These are the frozen research-harness measurements, not a speed guarantee for the generalized API, and fully GPU-resident lookup is faster. A separately frozen higher-fidelity S profile on four entirely new ~9K scenes achieved 12.96× compression, passed its preregistered quality gate, reduced actual returned bytes by 50.0% and query latency by 56.4% against the comparable global PQ52 range-read path; the earlier 16× S failure remains reported. See [method, API, full comparison and limitations](docs/spatial_pq.md).

**中文：** 空间分块特征压缩、局部解码、按需范围读取及压缩域精确检索；DINOv3-B独立验证全部通过，S在macro-AP未达到预设非劣门槛。适用受带宽和存储约束的大图特征库，不宣称所有任务精度提升或比显存常驻查询更快。

```bash
python -m pip install -e .
python -m scripts.demo_spatial_pq --output pq_demo
visual-debias-pq inspect pq_demo/index
python -m scripts.benchmark_spatial_pq --index pq_demo/index --queries pq_demo/queries.npy --output pq_demo/benchmark.json
```

**v0.2.1 collection extension:** deduplicate identical dictionaries across feature maps without re-encoding. A frozen 96-image VisA industrial anomaly pilot retained detection quality; initial 8× storage gate failed due to duplicate dictionaries, subsequently reduced to actual 12.30–12.50× via lossless collection packing, but dense resident anomaly scanning was slower. See [industrial evidence and CLI](docs/spatial_pq.md#shared-dictionaries-and-industrial-pilot-v021).

## Why?

The same physical patch may have substantially different embeddings when encoded at different positions in independent image tiles. This makes patch retrieval, comparison and stitching harder. Instead of deleting all features in a fixed channel subspace, fit a per-position additive field using exact matched-content overlaps in a few calibration scenes:

```
z(scene, tile, p) ≈ content(scene, global(p)) + b(p)
min_b Σ_edges w ||b(q) − b(p) − (z_q − z_p)||²
correct(z, p, strength) = normalize(z − strength · b(p))
```

The weighted graph solve fixes the zero-mean gauge **within each connected component**. If observations form a disconnected graph, relative offsets between components cannot be identified; components are explicitly reported. This is an approximation to nuisance effects, not a claim that all layout information is undesirable or that image geometry has been estimated.

Inspired by [DVT (ECCV 2024)](https://github.com/Jiawei-Yang/Denoising-ViT), [BFD](https://arxiv.org/abs/2601.05328), [INSID3 (CVPR 2026 Oral)](https://github.com/visinf/INSID3) and [FeatSharp (ICML 2025)](https://github.com/NVlabs/FeatSharp). Independently implemented; no upstream code/weights or author's dataset distributed.

![Overlap-calibration and frozen-embedding application workflow](docs/assets/workflow.svg)

## Evidence: actual independent aerial test

On 10 official Massachusetts Buildings test images, low-overlap 4-tile layout; pre-frozen field trained with 3 other train scenes, no test data fitting, all 2304 target tokens eligible in coordinate-unknown overlap retrieval. See [locked protocol](docs/tile_confirmatory_protocol.md) and [full result](docs/tile_confirmatory_results_2026-12-25.md).

| Method | Exact retrieval | Within 1 token | Building IoU |
|---|---:|---:|---:|
| Raw DINOv3-B | 1.64% | 1.85% | 38.65% |
| Blank-SVD projection (20) | 42.47% | 47.74% | 38.69% |
| RMS-matched position-mean subtraction | 61.10% | 67.33% | 38.25% |
| **Overlap field** | **65.68%** | **72.84%** | **38.87%** |
| Spatially shuffled field | 1.16% | 2.77% | 38.48% |

![Independent aerial exact-overlap retrieval benchmark](docs/assets/tile_benchmark.svg)

Eight of ten scenes improve over the strongest matched mean-field control; +4.59 percentage points scene-macro exact hit. Single-scene calibration variants all improved over equal-RMS mean controls on average, with different gain sizes. No unique segmentation speedup or broad cross-instance superiority claim. Zero-calibration transfer of the aerial field to ten native high-resolution DIV2K natural images also passed the separately frozen criterion: 51.50% exact vs matched BFD 49.30%, blank 44.34%, raw 15.64% ([protocol](docs/tile_cross_domain_protocol.md), [results](docs/tile_cross_domain_results_2026-12-25.md)). The preceding research ruled out several universal projection, confidence routing and geometric registration claims; negative experiments are intentionally retained. A [post-hoc diagnostic](docs/known_origin_and_translation_diagnostic_2026-12-25.md) confirmed that known-origin mosaic seam segmentation did not improve and reciprocal-NN translation recovery did not clearly beat the matched position-mean control. The supported scientific claim is fine-grained feature retrieval, not reliable blind registration.

A second [frozen complementary-DIV2K replication](docs/cross_backbone_replication_results_2026-12-25.md) confirmed the narrow 3-token-overlap primary result for DINOv3-S: **51.74% vs 49.06% matched mean (+2.68 pp), wins 8/10**; B/16 on the same new images gives 54.45% vs 53.13%. At 8-token overlap, however, blank projection outperforms graph for both sizes (S: 60.96% vs 55.70%; B: 66.17% vs 63.61%). This is a measured scope boundary, not a validated automatic selection rule.

A [multi-tile gallery development diagnostic](docs/cached_gallery_development_results_2026-12-25.md) failed the operational gate: with 16,128 candidates, graph Top1 46.27% vs matched mean 46.88%, and accepted-correct 9.46% vs 13.41%. Do not extrapolate paired-tile performance to reliable automatic multi-gallery retrieval. A [third frozen independent cohort](docs/calibration_resource_replication_results_2026-12-25.md) now confirms the specialized 9-crop calibration at 3-token overlap: **64.34% vs the 14-crop field 49.02%, matched 9-crop mean 40.92%, 10/10 image wins over 14-crop**. Actual separate encoder+fit timing 4.761→1.997 s (−58.05%) on the existing RTX4080 SUPER. But the same 9-crop field fails at 8-token overlap (23.61% vs blank 66.89%). The quality/resource claim applies only to the tested narrow-overlap recipe; no validated automatic choice across layouts, general matching or downstream segmentation.

The [locked fourth cohort using actual DVT](docs/dvt_independent_results_2026-12-25.md) uses the same DINOv2-S/14 backbone and a published author denoiser. Narrow-overlap exact graph 28.06%, DVT 23.24%, blank 27.70%, same-energy mean 26.35%, standard fixed effects 28.15%. **The prespecified +2 pp mean-control threshold failed** (+1.71 pp); at wider overlap blank also wins. This is a mixed direct baseline result, not a general cross-family or DVT superiority claim.

## Install core

Python 3.10+, NumPy; SciPy needed only to fit fields.

```bash
git clone https://github.com/AdeBryant/visual-debias.git
cd visual-debias
python -m pip install -e ".[tiles]"
python -m visual_debias.tile_demo
python -m visual_debias.cli --help
```

[Frozen benchmark manifest and reproduction commands](docs/reproduce_tile_benchmark.md) include exact data hashes and per-scene aggregate outcomes. Existing reproducible synthetic demo `python -m visual_debias.demo` remains available. The new tile demo is synthetic, not a benchmark. Core API runs on CPU; an optional on-device PyTorch adapter retains the calibrated field on GPU and applies it without additional encoder passes. On the local RTX4080 SUPER with preloaded 48×48×768 tile, verified API median 0.68ms (not end-to-end latency). Optional experiments need PyTorch, Pillow, OpenCV, scikit-learn and requests; supply the official DINOv3 checkout and authorized weights separately. No automatic model downloads. An offline local wheel build/install check was successful. A separate unauthenticated public clone on Linux/Python 3.12 passed 40 tests (one optional PyTorch test skipped), the synthetic demo, and an Apache-2.0 SPDX wheel build. See [public installation verification](docs/public_install_2026-12-25.md).

## Try the full CLI without model weights

Generate two different synthetic scenes, fit on one, audit the other and write a mosaic. Run from the source checkout in a fresh working directory:

```bash
python -m scripts.create_demo_tiles --output demo_tiles
visual-debias calibrate --manifest demo_tiles/calibration.json --output demo_tiles/field.npz
visual-debias audit --manifest demo_tiles/independent.json --field demo_tiles/field.npz --retrieval-queries 8 --output demo_tiles/audit.json
visual-debias stitch --manifest demo_tiles/independent.json --field demo_tiles/field.npz --taper --output demo_tiles/mosaic.npz
```

Verified on Windows: 380 directed synthetic queries, exact 56.32% → 100%; cosine drift 0.31373 → approximately zero. This constructed demonstration is designed to illustrate a known additive position effect, not a real-image result. The field, audit JSON, and mosaic are written locally, with exclusive output creation. Use a new directory for each run.

## Using precomputed tiles

A manifest contains one encoder/preprocessing identity, one fixed tile shape **in patch-token units**, and aligned tile origins within each scene. Each feature `.npy` is H×W×C or (H·W)×C. The input arrays may be unnormalized. Optional boolean canvas valid mask marks real covered patches; masked tokens are ignored. Paths are inside manifest's directory and files are read with pickle disabled.

```json
{
  "encoder_id": "my-encoder:checkpoint-sha:preprocessing",
  "tile_shape": [48, 48],
  "scenes": [
    {
      "id": "calibration-a",
      "canvas_shape": [48, 72],
      "tiles": [
        {"origin": [0, 0], "features": "tile_0.npy"},
        {"origin": [0, 24], "features": "tile_1.npy"}
      ]
    }
  ]
}
```

```bash
visual-debias calibrate --manifest calibration.json --output position-field.npz
visual-debias audit --manifest independent.json --field position-field.npz --retrieval-queries 32 --output audit.json
visual-debias apply --field position-field.npz --encoder-id my-encoder:checkpoint-sha:preprocessing --features tile_0.npy --strength 0.5 --output corrected.npy
visual-debias stitch --manifest independent.json --field position-field.npz --taper --output mosaic.npz
# Large canvases: bounded working memory, sequential NPY output directory
visual-debias stitch --manifest independent.json --field position-field.npz --taper --stripe-rows 16 --output mosaic_dir
```

Apply strength 0–1; 0 keeps normalized raw features, 1 is full subtraction. Fields are encoder/preprocessing/tile-grid specific. Calibration field archive stores metadata and connected-component statistics; no pickle. Audits reject calibration scene IDs by default; a caller is responsible for maintaining true scene-disjoint inputs. Stitching returns features and an explicit coverage mask, leaving invalid/uncovered cells zero; no fabricated data. See [API and integration notes](docs/tile_api.md). Row-striped stitching supports direct per-stripe consumption or sequential NPY output, without a full feature canvas or corrected scene copy. On a synthetic 312×312×768 aggregation-only CPU check, peak process RSS was 241.77 MiB vs 4,484.30 MiB dense, with small-scene dense/striped numerical parity and exact coverage. [Methods, limits and reproduction](docs/striped_mosaic_2026-12-25.md). A separate [real cached-feature comparison](docs/real_mosaic_resource_2026-12-25.md) using four distinct DINOv3 tiles and identical-format NPY writes measures 337.07→119.82 MiB process peak working set (−64.45%) on Windows, with exact feature and mask equality in three runs. This includes local load/aggregation/write but not encoder or calibration.

## Check calibration geometry before encoding

A sparse inference layout may be valid for applying an existing field but underdetermined for fitting one. Use `visual-debias plan-grid --manifest geometry.json --output plan.json --require-connected` before paying for encodings. The manifest needs only scene/canvas/tile origins and optional valid masks; no feature files, model weights or labels. Four corner tiles on an unmasked 48×48 grid with three-token overlaps produce 2,025 components, 1,764 isolated positions. See the [preflight recipe and exact counts](docs/tile_api.md#plan-calibration-geometry-before-encoding). The adapter also supports `--plan-only` from actual image dimensions. Connectivity is necessary, not a quality guarantee.

## Optional DINOv3 adapter

Use official DINOv3 repo and authorized local checkpoint; Meta's model terms apply separately. This example extracts native-scale tiles, does not resize source imagery, and explicitly marks incomplete outer patch cells invalid.

```bash
python -m scripts.extract_dino_tiles --images /path/to/calibration.tif --output calib_tiles --dinov3-repo /path/to/dinov3 --weights /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --source-revision 6876159a11b4df116f30f667f8c9888617df0751 --backbone base --tile 768 --stride 384
visual-debias calibrate --manifest calib_tiles/manifest.json --output position-field.npz
```

For the measured narrow-overlap DINOv3-B B9 recipe, use the explicit `--native-crop 1488 1488 --tile 768 --stride 368` calibration input, optionally `--valid-masks` (one Boolean NPY mask per source), **not** padded 1500px imagery. [Full real CLI reproduction and validation](docs/native_crop_recipe_2026-12-25.md) confirms 27 crops on three training images, one connected component, and matching field RMS. Apply to a distinct image at tile 768px / stride 720px for the tested 3-token overlap. This is an explicit choice, not a universal recommendation.

Repeat extraction with a distinct image and identical encoder/preprocessing, then use audit/stitch. For calibration, multiple differently placed overlapping tiles are needed; disconnected graph gauges constrain extrapolation.

## Reproducibility and boundaries

[Changelog](CHANGELOG.md) · [Third-party resource provenance](THIRD_PARTY.md) · [Citation metadata](CITATION.cff)

The first [CPU CI run](https://github.com/AdeBryant/visual-debias/actions/runs/51754123194) passed all four Windows/Ubuntu × Python 3.10/3.12 jobs, including source tests, no-weight demo, wheel build/license and installed CLI. The optional PyTorch test is skipped on core-only CI; local Windows PyTorch parity was verified separately. Standard public runners only, no model/data downloads, no artifact uploads, no credential secrets.

[Research charter](docs/long_term_roadmap.md) · [Field derivation and controls](docs/additive_field_2026-12-25.md) · [Backbone scale](docs/backbone_scale_2026-12-25.md) · [Low-overlap validation](docs/tile_low_overlap_scarce_2026-12-25.md) · [Independent official test](docs/tile_confirmatory_results_2026-12-25.md) · [Engineering verification](docs/engineering_verification_2026-12-25.md)

Do not claim universal debiasing or that correction removes all position. Position and context are entangled; the additive field may hurt semantic relationships, and small overlap restricts identifiable components. The original source of this project is licensed under [Apache-2.0](LICENSE). Third-party implementations, model checkpoints, images and labels retain their respective terms and are not included. Use only lawful, appropriately licensed local weights and imagery. Contributions are welcome; see [contribution guidelines](CONTRIBUTING.md).

[青年开源种子计划现阶段技术与工程证据（中文）](docs/seed_readiness_2026-12-25.md) · [历史验收快照](docs/研发验收与金种子候选项目评估.md)

[Pinned candidate acceptance and source installation](docs/release_candidate_acceptance_2026-12-26.md) · v0.1.0 source candidate verified 2026-12-26.

