# Third-party downstream feasibility: μSAM and Slideflow

Two real upstream open-source workflows were evaluated against strong, simple storage controls. Neither met its prospectively defined development gate. No downstream plugin, production API change, independent held-out result, clinical diagnostic claim, or third-party adoption is claimed.

## μSAM: raw decoder activation cache

The [μSAM report](microsam_probe.md) records the actual library's encoder-cache and point-prompt segmentation integration on real organoid microscopy data. Original unquantized direction and magnitude roundtrip preserved masks exactly. FP16 Zarr saved 2.11× and retained mask fidelity. SpatialPQ saved 5.84–10.69× but median paired mask IoU was 97.49–98.19%, min as low as 21.81%, and p95 click latency was 2.3–2.6× native. All three fixed ranks failed the development gate. The external study's 15 test frames remain unevaluated. This is a demonstrated limitation, not a successful plugin.

## Slideflow: real whole-slide feature grid and sparse tissue search

Actual [Slideflow 3.0.2](https://pypi.org/project/slideflow/3.0.2/) commit `c596d2cf1bc1a22784ab77df4b506273c4c0684b` on Windows, GPU RTX 4080 SUPER, torch 2.6.0+cu124, torchvision 0.21.0+cu124. Native `sf.WSI`, `qc('otsu')`, and `sf.build_feature_extractor('resnet50_imagenet', tile_px=256, backend='torch')` produced the genuine native masked grid, not a simulated feature tensor. ResNet50 postconv 2048-dimensional ImageNet weights `resnet50-11ad3fa6.pth`, SHA256 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`. Not a pathology foundation model or clinical classifier. Mixed precision disabled for the frozen encoder; explicit float32 grid extracted once, then cast to the native default float16 output precision for comparison. Storage comparisons are local serializations of the native WSI grid (sparse valid-only FP16 array + coordinates, and compact FP16 Zarr), not assertions about the storage backend of Slideflow's separate DatasetFeatures.export workflow.

Data: [CAMELYON16 official public CC0 data on AWS](https://registry.opendata.aws/camelyon/), `CAMELYON16/images/` and `CAMELYON16/annotations/` objects checked against original published MD5. Before reading content, selected by smallest file sizes among annotated training slides and separate annotated test slides:
- Calibration and fixed linear classifier: tumor_091.
- Development: tumor_084.
- Reserved, downloaded but not encoded/evaluated: test_065, test_046.

Initial default Windows libvips pyramid/secondary filter route failed on the portrait dev image: 267 of 3,145 proposed tiles and no positive tile labels, with explicit region crop errors. That run is invalid and excluded; its metadata is preserved, no quality result reported. No upstream patch or hand-written read emulation. Used documented native level-0 reader option, disabled additional per-tile grayscale/whitespace filtering but retained upstream Otsu QC, for both train and dev in the separate final run. Independently verified vendor MPP from official OpenSlide 4.0.1.2 (0.226321 × 0.226316 μm) and passed native WSI's `mpp` argument. Native requested and returned inventories must match exactly.

| Role | Whole-slide dimensions W×H | Valid feature tile count | Grid H×W×C | Tiles with usable annotation |
|---|---:|---:|---:|---:|
| Train | 61,440×53,760 | 1,959/1,959 | 95×108×2048 | 1,930 (113 positive) |
| Development | 65,536×86,016 | 3,145/3,145 | 152×115×2048 | 3,065 (123 positive) |

Tile 256px covers 128 μm physical size at level 0 and no overlapping strides. Actual upstream grid coordinates, valid foreground mask and original vector magnitudes retained and charged to the compressed store. Negative/exclusion XML polygons removed from positives, annotated tissue-overlap ≥25% positive, ≤1% negative, other/invalid excluded; the fixed logistic head trained on the labeled training slide only with train-only feature standardization. Thirty-two train-source queries (sixteen per class), all methods rank the same valid labeled candidate set. The compressed result uses exact compressed-domain ranking with expanding overfetch until at least ten eligible tiles exist, verified against an independently materialized compressed gallery (32/32 query orders for both ranks). This certificate does **not** mean exact neighbors of the original representation. Measured raw search uses a prepared resident normalized gallery (not repeated normalization); compressed search CPU selective file-backed. Warm local 4×4 ROI access on identical 64 trace locations; native NumPy mmap and compressed Zarr compared, no physical disk/network claim.

Acceptance prior to valid development run: ≥2× actual bytes reduction over sparse valid-only FP16 serializer, balanced accuracy loss ≤1 percentage point, AUROC loss ≤0.02, original Top-10 recall ≥0.80, P@10 loss ≤1 percentage point, ROI p95 at most 1.1× FP16 Zarr. First passing rank256/512 on dev only; none passed, test remains sealed.

| Method | Actual storage | Balanced acc. | AUROC | Semantic P@10 | Original Top10 recall | p95 ROI ms |
|---|---:|---:|---:|---:|---:|---:|
| Raw FP32 reference | — | 57.12% | 0.7968 | 51.56% | 100% | 0.036–0.040 (NPY mmap) |
| FP16 valid-only bag | 12,958,810 B | 57.11% | 0.7968 | 51.56% | — | — |
| FP16 Zarr grid (same precision) | 6,200,633 B | 57.11% | 0.7968 | 51.56% | — | 2.76–2.78 |
| SpatialPQ 256 | 5,435,544 B | 63.95% | 0.8564 | 51.88% | 47.19% | 0.978 |
| SpatialPQ 512 | 10,032,281 B | 58.06% | 0.8276 | 50.94% | 46.88% | 1.853 |

Fidelity of the fixed head was numerically improved on one development slide; not independent accuracy improvement or diagnostic evidence. The rank256 store was 2.38× smaller than sparse FP16 but only 1.14× smaller than compressed FP16 Zarr, which naturally compresses the mostly empty grid; rank512 was larger than Zarr and fails the storage gate. Rank256 ROI p95 roughly 64.6% faster than Zarr in a warm local trace but slower than simple NPY mmap. Resident raw Top10 p95 0.65–0.78ms; compressed masked search 18.0–30.1ms. Original-neighbor recall about 47%, decisively below the predeclared 80% bar. No test-set rerun, no profile release. A sparse-coordinate-aware codec or approximate semantic-only retrieval with carefully scoped guarantee would be a distinct future research direction rather than a retrospective pass.

See [aggregate development results](benchmarks/slideflow-development-v1.json) and the [experiment script](../scripts/validation_phase7/benchmark_slideflow.py). For reproduction, download the listed authenticated public source objects from the official bucket (CC0), place TIFF and XML under `slideflow-camelyon-data/` and check hash. Use a separate environment with working headless Slideflow 3.0.2, torch 2.6 / torchvision 0.21, OpenSlide 4.0.1.2, pyvips3.1.1 and system libvips (Windows isolated pyvips-binary8.18.8 tested; headless only) plus necessary dependencies. Set `SF_BACKEND=torch` and `SF_SLIDE_BACKEND=libvips`; set torch cache to authorized location. Default torchvision weights are official; verify checksum above. Run the script from a fresh directory with the pinned VisualDebias v0.4.0 package importable: `prepare-train`, `prepare-dev`, `dev`. Reserve test paths unless dev passes; they remain deliberately unrun and unverified. None of the raw images, masks, weights, feature arrays, learned dictionaries, or third-party source are redistributed.

## Practical conclusion

VisualDebias remains a normalized dense-embedding storage and selective retrieval research component. These two upstream applications were exercised rather than merely listed, but they reveal separate unmet requirements: decoder activation fidelity and sparse-grid exact original-neighbor retention. The strongest existing native controls are not always large raw baselines. Do not claim official upstream integration or adoption from these results. Existing production version and APIs are not modified by these research-only experiments.
