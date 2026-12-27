# SpatialPQ: spatial residual feature storage and certified retrieval
     
An experimental high-resolution feature index for model-agnostic H×W×C dense feature tensors. Position calibration and stitching in VisualDebias v0.1 remain available; SpatialPQ is an independent optional stage **after** feature extraction/stitching. No image model is required by the CPU codec. Coordinates are **native token** row/column coordinates, not original pixel coordinates.
     
## Quick start
     
```bash
python -m pip install -e .
python -m scripts.demo_spatial_pq --output pq_demo
visual-debias-pq inspect pq_demo/index
python -m scripts.benchmark_spatial_pq --index pq_demo/index --queries pq_demo/queries.npy --output pq_demo/benchmark.json
```
     
The demo is synthetic, for workflow verification only. For your own precomputed, scene-disjoint calibration features:
     
```bash
visual-debias-pq fit train_scene1.npy train_scene2.npy --rank 160 --block-size 16 --centroids 256 --output calibration.npz
visual-debias-pq encode new_scene.npy --calibration calibration.npz --output scene_index
visual-debias-pq roi scene_index --bounds 10 20 42 52 --output roi.npy
visual-debias-pq search scene_index example_query.npy --k 10 --mode certified
```
     
For CUDA, install `.[gpu]`, add `--device cuda` to fit/encode/search; default query precision is float64, optional `--precision float32` for throughput. `--mode full` reads all compressed suffix records and gives a reference for certified search. `--mode approximate` fixes a prefix-only shortlist without guarantees. `--mode cached --device cuda` loads the suffix into GPU memory and performs exact full compressed search; typically fastest if the gallery fits. CLI output creation refuses to overwrite. The optional query benchmark reports warm local file-API bytes, requests and timings, not physical I/O or cloud network egress.
     
Python:
     
```python
from visual_debias.spatial_pq import SpatialPQCodec, SpatialPQIndex
# fit independent HWC training maps; do not fit on evaluation labels
codec = SpatialPQCodec.fit(train_maps, rank=160, block_size=16)
with codec.encode(feature_map, "scene_index", device="cpu") as index:
    roi = index.decode_roi(10, 20, 42, 52)
    result = index.search(query, k=10)
    print(result.coordinates, result.read_bytes, result.range_requests)
with SpatialPQIndex.open("scene_index") as index:
    # optional CUDA engine retains packed prefix only
    from visual_debias.spatial_pq_torch import TorchSpatialPQSearcher
    with TorchSpatialPQSearcher(index, precision="float32") as engine:
        result = engine.search(query, k=10)
```
     
## Storage and certificate
     
Each 16×16 token block stores an FP16 mean anchor. Fit an orthogonal residual basis and independent two-dimensional product-quantization codebooks on training maps. Store each token's residual code in a fixed-width prefix and suffix, plus FP32 reconstruction norm and an upward-rounded FP32 suffix coefficient norm. Native raster locations are mapped to deterministic block-major order and recovered without storing a per-token coordinate table on disk. A local ROI reads only its code rows and anchors; no uncompressed feature sidecar is needed.
     
For normalized query q, anchor a, basis V and decoded coefficient c, the compressed score is
     
```
score(q, token) = (q · a + (Vᵀ q) · c) / stored_norm
upper = prefix_score + ||(Vᵀ q)_suffix|| · ||c_suffix|| / stored_norm + numerical_guard
```
     
The query reads a seed shortlist's suffix scores, then uses the conservative bound to skip rows that cannot reach the current kth score. Remaining suffix records are read in contiguous page ranges, with a per-query page cache. The result uses deterministic raster-index order for exact score ties. The score certificate applies **only to the compressed index and the selected numerical backend**, not to exact nearest neighbors of the original FP16 features, category correctness or unseen models. Float64 is the reference; CUDA and FP32 are optional. Integrity hashes catch accidental corruption; they are not cryptographic authentication. Default open reads components once to verify hashes, excluded from individual-query timings; skipping verification is appropriate only for an already verified immutable, trusted index. The engine is single-query/single-thread per searcher; use separate instances for concurrency.
     
## Independent real-image evidence (research implementation, not release-API timings)
     
Five prospectively selected, geographically disjoint full LandCover.ai v1 scenes, one ~4K and four ~9K images; four training scenes, two development scenes, no calibration or parameter selection on the five test scenes. Both DINOv3-B/16 and DINOv3-S/16 use 768-pixel tiles, stride 40 tokens, Hann aggregation, FP16 reference. DINOv3 B model and S model share a family, so this is not cross-family evidence. Five classes: background, buildings, woodland, water and roads. Ground truth is native 16×16-token majority, not full-pixel segmentation. Fixed independent logistic heads classify dense tokens; cross-scene queries use another held-out scene's labeled tokens (32/class), same query vectors for codecs; actual query timing uses 12/class. The two tasks are semantic classification and class-level retrieval, not independent domains or instance-level retrieval.
     
| Model and method | FP16-relative storage compression | mIoU | Macro AP | Semantic P@10 | Original-neighbor R@10 |
|---|---:|---:|---:|---:|---:|
| B FP16 | 1× | 55.94% | 83.38% | 69.48% | 100% |
| B PCA-INT8 | 15.96× | 56.22% | 83.01% | 68.64% | 59.03% |
| B raw PQ8 | 15.91× | 60.17% | 81.78% | 70.31% | 57.24% |
| B balanced PCA-PQ8 | 15.63× | 55.73% | 82.92% | 70.09% | 67.51% |
| B global PCA-PQ2 | 14.69× | 55.49% | 83.00% | 69.86% | 65.60% |
| **B spatial PQ** | **16.24×** | **55.79%** | **83.01%** | **70.10%** | **67.96%** |
| S FP16 | 1× | 48.81% | 73.52% | 58.69% | 100% |
| S PCA-INT8 | 15.98× | 45.68% | 70.52% | 58.44% | 43.05% |
| S raw PQ8 | 15.91× | 50.30% | 70.78% | 60.95% | 40.68% |
| S balanced PCA-PQ8 | 15.77× | 48.56% | 72.36% | 59.01% | 53.78% |
| S global PCA-PQ2 | 13.67× | 48.57% | 72.40% | 58.63% | 54.90% |
| **S spatial PQ** | **16.27×** | **48.22%** | **71.98%** | **59.50%** | **56.25%** |
     
Storage includes codebooks, basis, anchors, prefix, suffix and norm metadata. The same pre-registered gate required mIoU, macro AP and semantic retrieval precision within one percentage point of FP16 for both models. B passes entirely. **S fails the macro-AP gate (−1.54 pp), although mIoU and semantic retrieval precision pass.** No subsequent tuning on these test scenes. Raw PQ8 has higher mIoU on these particular fixed-head tests, but lower AP and weaker exact original-neighbor preservation; no universal quality advantage is claimed.
     
Real single-query packed prefix scan + local page-range suffix read + GPU direct-score lookup, average of five scene medians, same block-major layout and range API:
     
| Model | Global PCA-PQ2 | SpatialPQ | Reduction |
|---|---:|---:|---:|
| B actual returned suffix bytes/query | 1,869,824 B | 821,658 B | 56.1% |
| B total latency | 10.036 ms | 4.722 ms | 53.0% |
| S actual returned suffix bytes/query | 2,157,304 B | 795,360 B | 63.1% |
| S total latency | 10.752 ms | 4.284 ms | 60.2% |
     
All 600 certified queries (300 per model) matched their own complete compressed-domain top10; 0 discrepancies, 0 numeric ties. Warm local file API only; not physical SSD bytes or a network service. Full resident GPU lookup was faster (spatial B 2.799 ms, S 2.700 ms); fixed512 approximate was also faster but returned occasional different neighbors. Original-neighbor recall lower than 100% is real compression loss. Prior art includes [Visual Token Codec](https://arxiv.org/abs/2608.08832) and the [ICCV 2025 feature coding benchmark](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Gao_Feature_Coding_in_ICCV_2025_supplemental.pdf); no claim to invent PQ, block storage or Cauchy–Schwarz.
     
The production API was separately smoke-tested on the two previously opened ~4K development scenes using the frozen calibration. CPU/GPU certified results matched full compressed search. Per-image dictionary accounting gave about 14.86–15.44× compression; later packed GPU prototype warm local certified query medians around 2.59–2.96 ms (depending on model/scene). On these small warm files the complete scan may be faster, despite reduced bytes. **Do not interpret the experimental independent-test timings as a measured guarantee for the general-purpose API or remote deployment.** Use the benchmark on your own data and storage.
     
Source dataset: [LandCover.ai v1](https://landcover.ai.linuxpolska.com/), CC BY-NC-SA 4.0 research data; only aggregate results reported here. [DINOv3](https://arxiv.org/abs/2508.10104) model and weights subject to their own terms. No imagery, labels, pretrained weights, feature arrays, trained codebooks or third-party assets are distributed. Fit a calibration from your own authorized feature maps.


## Exact independent research split and calibration recipe

- Train: N-33-119-C-c-3-3, N-33-96-D-d-1-1, N-34-66-C-c-4-3, M-33-32-B-b-4-4. Development: N-34-61-B-a-1-1, N-33-60-D-c-4-2. Held-out (fixed order): N-34-97-D-c-2-4, M-34-5-D-d-4-2, N-34-140-A-b-3-2, M-33-48-A-c-4-4, M-34-77-B-c-2-3. Original dimensions respectively 4230×4672, 8825×9441, 8865×9579, 8973×9429, 9142×9423. Non-official full-image grouped split, no geographical bbox overlaps among the 11 original maps in their common user-defined WGS84 Transverse Mercator coordinate system. Do not select based on class composition or test outcomes.
- Use DINOv3 official code revision 6876159a11b4df116f30f667f8c9888617df0751, B/16 and S/16 authorized local checkpoint files. Native RGB; ImageNet normalization; tile 768 px, stride 640 px (40 native tokens), edge anchors cover remaining full native patches, separable Hann weights. Normalize dense embedding, blend and normalize; FP16 feature file. Calibration operates on two fixed native 1488px regions near 20% and 80% of factored extent per training image. Spatial block 16×16 tokens; training-only uncentered residual covariance basis rank160 B/72 S; 2D PQ 256 centroids, 16 Lloyd iterations, fixed RNG. Code prefix/suffix respectively 40/40 B, 18/18 S bytes/token; two float32 norm values, one mean FP16 vector per block. Global PQ2 uses ordinary global centered PCA rank192/96, no block means, same 2D PQ. Raw PQ8 and balanced full-space PCA-PQ8 also tested. Report total real files, including dictionaries and metadata, not nominal bits alone.
- Fixed logistic head labels are sampled only on training crops (up to400 per class per crop), never for codec fitting or retrieval candidates. B uses the preexisting dense-trained head; S uses the sparse native feature head separately trained on the same training-source regions. Each is shared unchanged among its arms. Test pairs follow the cyclic order above; 32 query tokens/class from the next held-out source; first12/class for query timing. Seed 20261226+8801 B and +8802 S. All five scenes evaluated once. Average scenes equally. The release API is a robust implementation of the mechanism but numerical precision/normalization and format overhead can differ from the frozen research harness; do not represent the synthetic demo as exact benchmark replication.

## Additional prospectively frozen S high-fidelity profile (different fresh scenes)

The first S 16× test missed the macro-AP criterion; we did not retune or reuse those five scenes. A separate quality-oriented profile was calibrated on the original independent S training scenes and two development scenes: rank96 / 48 two-dimensional PQ groups, 24-byte prefix + 24-byte suffix, the same 16×16 anchors and 8-byte norm metadata. A similar-rate global PCA-PQ2 comparator uses rank104 / 52 groups. The new four source maps (M-34-68-B-a-1-3, M-34-55-B-b-4-1, N-34-94-A-b-2-4, M-34-32-B-b-1-3; respectively 9243×9594, 9147×9556, 8746×9697, 9075×9607 pixels) were selected from archive metadata before access, exclude all 11 previously used map names and coarse sheet prefixes, and are verified spatially disjoint in the common georeference. The already-frozen S task head and cyclic independent queries are identical for all arms. All four fresh scenes evaluated once, no tuning.

| Method | Compression vs FP16 | mIoU | Macro AP | Semantic P@10 | Semantic P@100 | Original neighbor R@10 |
|---|---:|---:|---:|---:|---:|---:|
| FP16 reference | 1× | 55.42% | 78.51% | 63.16% | 61.30% | 100% |
| Global PQ52 | 12.76× | 55.16% | 77.65% | 63.23% | 61.26% | 55.31% |
| Old S spatial PQ36 | 16.26× | 55.04% | 77.66% | 62.48% | 60.84% | 55.94% |
| **S spatial PQ48 quality profile** | **12.96×** | **55.22%** | **78.01%** | **63.16%** | **61.29%** | **62.11%** |

The quality profile meets every prospectively registered primary gate on this new cohort: ≥12× complete compression; mIoU/macro AP/P@10/P@100 each no more than 1 percentage point below FP16; similar or better semantic performance at smaller equivalent-budget storage than global PQ52; all 240 certified queries preserve full compressed-domain Top10; actual suffix bytes per query 1,330,576 vs 2,663,613 (−50.0%) and total query mean-of-scene-median latency 5.991 vs 13.747 ms (−56.4%). All four scenes benefit in returned bytes and end-to-end query latency against global PQ52. Full GPU cache still faster (3.419ms spatial vs 3.426ms global); the same spatial code full suffix stream 5.925ms was marginally faster than local certified range mode. This result supports a **quality/storage trade-off** at ~13×, not a repair of the original 16× holdout failure or a new universal speed claim. Users can fit rank96 for 384-channel maps with the generic API; no fit weights bundled. These remain research-harness measurements, not a performance contract for the production API.

## Shared dictionaries and industrial pilot (v0.2.1)

For collections of feature maps encoded with **the same fitted calibration**, a self-contained index per image repeats identical dictionary bytes. `SpatialPQCollection.pack` stores one verified dictionary and copies the exact original per-image code arrays and anchors. It never refits or re-encodes; source indices are unchanged. A collection is portable as a directory, without external links. Per-scene storage excludes the shared dictionary; collection storage includes it once plus manifests.

```python
from visual_debias import SpatialPQCollection
collection = SpatialPQCollection.pack({"a": "index_a", "b": "index_b"}, "collection")
with collection.open_index("a") as index:
    roi = index.decode_roi(2, 3, 10, 11)
    result = index.search(query, k=10)
print(collection.storage_bytes)
```

```bash
visual-debias-pq pack --scene a=index_a --scene b=index_b --output collection
visual-debias-pq collection-info collection
visual-debias-pq inspect collection --scene a
visual-debias-pq roi collection --scene a --bounds 2 3 10 11 --output roi.npy
visual-debias-pq search collection query.npy --scene b --k 10
```

The legacy standalone index workflow is unchanged. Packing rejects different dictionary bytes and existing output paths. The original collection format only organizes per-scene indices; v0.4 adds the separate [CPU CollectionSearcher](adaptive_search.md) for global compressed-domain top-k. Neither claims exact original-FP16 rankings.

### Independent industrial anomaly detection pilot

[VisA](https://github.com/amazon-science/spot-diff) (ECCV 2022; official one-class split; dataset CC BY 4.0), categories candle and capsules. Per category: 24 training-normal images for calibration, another 24 disjoint training-normal gallery images, 24 normal and 24 anomalous test images. 96 held-out test images total. DINOv3-S dense patches, long edge capped at 1280 without upsampling. Cosine nearest-normal-bank anomaly score, mean top 1% for image score; token ground truth is any positive pixel within a native patch. The test was run once using frozen parameters, no test labels for model or calibration selection. Both compression approaches used a shared training calibration in each category but persisted separate per-image files in the original run.

| Macro-average across two categories | FP16 | Global PCA-PQ2 | SpatialPQ |
|---|---:|---:|---:|
| Image AUROC | 94.835% | 94.878% | 95.052% |
| Token AUROC | 97.671% | 97.759% | 97.794% |
| Token AP | 54.238% | 54.001% | 54.205% |
| Mean category-median query (ms) | 19.235 | 35.538 | 50.310 |

The compressed-domain anomaly score uses a dense batched scan, not certified range search. The original quality gates were met, but **the preregistered 8× actual gallery-storage requirement failed** (7.51× candle, 6.51× capsules); repeated dictionaries were charged to each stored index. The spatial resident bank tensor footprint fell by about 72.8%, but the dense scan was slower and query transient GPU memory was higher. This is not evidence of universal acceleration.

After freezing these results, the collection implementation was verified without rerunning the held-out anomaly test or modifying any feature code. The new layout copies one identical dictionary per category and stores every original code array byte-for-byte. All 192 payload-file checksums, 48 per-image ROI comparisons, and 48 normal-gallery-query result comparisons matched exactly. Actual file totals include the collection manifests.

| Category | FP16 gallery | Original SpatialPQ | Packed SpatialPQ | Packed global control |
|---|---:|---:|---:|---:|
| candle | 106,171,392 B | 14,145,480 B (7.51×) | 8,490,979 B (12.50×) | 8,020,070 B (13.24×) |
| capsules | 78,154,752 B | 12,010,440 B (6.51×) | 6,355,939 B (12.30×) | 5,977,190 B (13.08×) |

The global control was also packed by copying the identical dictionary once. It is smaller and faster for this resident-bank dense scan; spatial indexing is intended for spatial ROI and selective reads instead. The engineering correction removes duplicate bytes, not a retrospective pass of the original storage gate. No VisA images, masks, encoder weights, fitted codebooks or feature data are redistributed.
