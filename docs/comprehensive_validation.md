# Phase 5: independent cross-family and workload validation (research evidence)

This supplements the frozen earlier experiments; it does not replace their
negative results. This is a bounded research comparison, not certification
of production deployment, actual user adoption or general superiority.

## Natural-image foreground classification and feature retrieval

[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) official dataset,
CC BY-SA 4.0. Official trainval/test lists, 37 breeds, two images per
breed in each split selected by a deterministic SHA-256 order before
reading their images or masks. 74 training and 74 independent test images.
No substitutions. Pinned [DINOv2-S](https://huggingface.co/facebook/dinov2-small/tree/8c0210022ead0e9012784aecff426ff6613bf835)
(patch14, C384) and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/4cc56155249b33c56cf4c00db1cb66c4462cd17a)
(patch32, C768, interpolated position embeddings) on CPU. Same 448×448 image
resizing, own documented channel normalization, final patch tokens unit
normalized FP16, no encoder fine-tuning. Native patch binary foreground or
background only if >50% of all pixels bear that trimap label; ambiguous
boundary tokens ignored. Separate logistic classifier for each model, trained
exclusively from its 74 training images, at most 128 tokens per class per
image. Every cache arm for that model uses the same classifier and query set.

Two profiles were frozen before data access: rank C/4 and C/2, two-dimensional
PQ groups and 256 centroids, 8 Lloyd iterations, 256 samples per map (or all
if fewer), fixed seed 20261227, block16 DINOv2/8 CLIP. The global comparator
uses train-only centered PCA and actual Faiss ProductQuantizer (2D subgroups,
same ranks, centroid count, samples, training-only seed). Both are assessed
on the identical frozen test set without test tuning. Global codebook, basis
and mean persisted once; per-image codes and reconstruction norms stored.
SpatialPQ collection packed one shared dictionary. All actual persistent
bytes include metadata; raw FP16 NPY and compressed lossless Zarr/Zstd also
include per-image files. These profiles are matched by rank and number of
PQ code bytes, not exactly equal total rate: global costs less; a matched-byte
quality frontier would be a separate experiment. 5,000 paired bootstraps
over the **37 breed clusters**, not independent tokens.

| Encoder, profile | Raw FP16 mIoU | Global PCA-PQ mIoU | SpatialPQ mIoU | Spatial vs FP16 (pp, 95% breed bootstrap) | Spatial actual compression | Global actual compression |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2-S quarter | 97.212% | 96.750% | 97.022% | -0.189 [-0.273,-0.105] | 12.01× | 13.82× |
| DINOv2-S half | 97.212% | 97.036% | 97.101% | -0.111 [-0.195,-0.034] | 6.67× | 7.19× |
| CLIP-B/32 quarter | 92.775% | 92.477% | 92.797% | +0.022 [-0.259,+0.301] | 7.74× | 9.85× |
| CLIP-B/32 half | 92.775% | 92.655% | 92.995% | +0.220 [-0.072,+0.550] | 4.41× | 5.02× |

Foreground task quality is substantially preserved under these conditions,
without claiming a statistically significant CLIP gain. Global is smaller in
all four profiles, and its small-region lookup is faster. The CLIP image maps
are only 14×14 tokens and dictionary/multi-file metadata is material; after
shared packing they compress less than DINOv2. The raw and Zarr predictions are
exactly equivalent. Small images do not establish advantages for all storage
systems or compression configurations.

| Encoder, profile | Global original-neighbor recall@10 | Spatial original-neighbor recall@10 | Global semantic P@10 | Spatial semantic P@10 |
|---|---:|---:|---:|---:|
| DINOv2 quarter | 83.58% | 84.05% | 84.73% | 85.68% |
| DINOv2 half | 88.72% | 89.53% | 85.20% | 85.68% |
| CLIP quarter | 80.47% | 81.15% | 76.89% | 77.30% |
| CLIP half | 88.72% | 87.91% | 76.49% | 77.09% |

A fixed query token from the other held-out image of the same breed was
selected separately from each available foreground/background class. All
148 queries per model/profile were evaluated; two profiles × two models
= **592 ordered compressed-domain Top10 comparisons with zero discrepancies**
against the exact same compressed index's full search. This does not mean
original FP16 retrieval is exact. The certified path was slower than the
same-code full search on both tiny feature-map sizes. CLIP returned page-read
bytes even slightly exceeded full streaming in this setting; the extra page
overhead is real. Do not use certified range access indiscriminately.

[Aggregate results, including paired per-image metrics](benchmarks/phase5-pets.json)
and [frozen selection protocol](benchmarks/phase5-pets-plan.json).
The two model weights, actual imagery, labels, trained dictionaries and feature
arrays are **not** redistributed. See the [validation scripts](../scripts/validation_phase5/).

### Additional near-matched-total-byte Faiss control

The primary rank-matched global control was smaller. To avoid an unfair
claim that spatial coding is more accurate at the **same storage**, we added
one separate **storage-only rank determination after the primary results
were frozen**. Global rank is the largest even rank predicted to fit the
already measured spatial collection byte count, using only the number of
tokens and exact per-code/group dictionary costs (reserve a few bytes for
metadata). No test labels or quality metrics determine this rank. All four
new global settings were evaluated once; prior frozen results remain unchanged.

| Encoder/profile | Spatial actual bytes | Global actual bytes (rank) | mIoU spatial | mIoU global | Spatial minus global (pp; 95% breed bootstrap) |
|---|---:|---:|---:|---:|---:|
| DINOv2 quarter | 4,845,098 | 4,777,836 (110) | 97.022% | 96.862% | +0.160 [0.050,0.289] |
| DINOv2 half | 8,728,181 | 8,660,844 (206) | 97.101% | 97.039% | +0.061 [-0.062,0.179] |
| CLIP quarter | 2,877,911 | 2,876,612 (246) | 92.797% | 92.583% | +0.214 [-0.115,0.586] |
| CLIP half | 5,057,024 | 5,055,428 (438) | 92.995% | 92.670% | +0.325 [0.058,0.610] |

The near-rate global files use within 1.4% less storage than their spatial
controls. The spatial numerical mIoU advantage is small in all four cases;
two paired intervals include zero. At the same near-rate, **global preserves
the original FP16 neighbor ranking better** in all four cases:
DINOv2 quarter/half 85.27%/89.73% recall@10 vs spatial 84.05%/89.53%,
CLIP quarter/half 83.58%/90.00% vs spatial 81.15%/87.91%. Spatial semantic
P@10 remains slightly higher (85.68% vs 84.59%/85.14% for DINOv2,
77.30%/77.09% vs 76.76%/76.69% for CLIP). This is useful evidence of a
representation/task trade-off, not dominance across all metrics. The small
map latency disadvantage documented above remains. It is not an independent
new test set; it is an additional rate-only comparator on the same fixed
cohort, transparently declared after the original test.

[Near-rate data and paired image metrics](benchmarks/phase5-matched-pq.json).

## Independent full ~9K large-image cache integration

Four original phase-3 **training-only** LandCover.ai source images were used
for calibration/classifier training (fixed central 2688×2688 crops):
N-33-119-C-c-3-3, N-33-96-D-d-1-1, N-34-66-C-c-4-3 and M-33-32-B-b-4-4.
Two full original source images from previously unused coarse map-sheet
prefixes were selected before image/mask access:
M-33-20-D-c-4-2 (9095×9636 px) and M-33-7-A-d-2-3 (9081×9711 px).
All six source bounding boxes are non-overlapping in the shared projection.
Data: [LandCover.ai v1](https://landcover.ai.linuxpolska.com/) research license
(CC BY-NC-SA 4.0). DINOv2-S, non-overlapping 448px tiles, input-edge reflect
padding, remove padding and incomplete trailing partial tokens; retain
full valid native patch extent (9086×9632 and 9072×9702 px; 688×649 and
693×648 tokens respectively). No test data is reused to calibrate. Training
has all five label classes, although buildings are rare; the second test
map has no water. Native token-majority labels, not per-pixel full-model
segmentation. Frozen rank96, block16, 256 centroids, 8 iterations,
3000 samples/map, seed20261227; exact same v0.3.0 Xarray/Dask downstream
classifier and benchmark as in the smaller integration pilot.

| Cache provider | Actual two-image storage | Mean accuracy | Mean mIoU | Mean of scene-median warm ROI | Full cached classifier, mean |
|---|---:|---:|---:|---:|---:|
| FP16 NPY | 687,802,624 B | 87.058% | 46.731% | 3.614 ms | 1.314 s |
| FP16 Zarr Zstd | 633,283,071 B | 87.058% | 46.731% | 17.210 ms | 2.567 s |
| SpatialPQ | 53,386,924 B | 87.127% | 46.815% | 9.428 ms | 4.136 s |

Compression 12.88× vs actual NPY, 11.86× vs this lossless Zarr;
mean mIoU +0.084 pp, accuracy +0.069 pp, prediction agreement 97.03% and
mean ROI cosine 0.9722 relative to NPY. The first scene's rare-building
IoU actually fell 13.67→12.25%, illustrating why mean accuracy alone cannot
prove fidelity of rare classes. **No claim of SOTA segmentation** or statistical
significance from two test scenes. The same fitted head has low absolute mIoU
across independent land-cover scenes and a missing class in one target.
The Zarr cache is lossless and has identical predictions. Spatial warm
ROI time was 45.2% lower than this Zarr configuration but ~2.61× slower
than raw NPY. Full classifier was ~3.15× slower than NPY and ~1.61× slower
than Zarr; no universal task acceleration. Mean first open 6.45/5.75/58.60ms
(NPY/Zarr/Spatial). Encoder runtime and index construction are separate.
[Full cache measurements](benchmarks/phase5-large-cache.json),
[frozen full-map plan](benchmarks/phase5-large-plan.json), 
[aggregate source metadata](benchmarks/phase5-large-source-metadata.json).

### Causal access test on the same exact compressed index

This directly tests the benefit of selective suffix access, rather than
comparing two different codecs. Both full ~9K maps above use the same stored
SpatialPQ index, same per-scene query vectors and top10, same CPU code and
numerical precision, alternated full/certified order. Up to four fixed raw
query tokens per available class from the other held-out scene, 16 and 20
queries respectively. Both modes are evaluated warm and with suffix-only
Linux POSIX_FADV_DONTNEED and mmap MADV_DONTNEED before each access. Prefix
remains as warm as practical. No global cache flush or elevated ability.

The process's Linux `/proc/self/io` read_bytes counter is measured across
each actual query. Warm trials returned zero physical-read counter increments;
during cold-advised trials, **nonzero process storage-read accounting was
observed**, independent of explicit file-API suffix byte counts. DONTNEED
is advisory and the process counter is not an instrumented physical SSD
or cloud network throughput measurement; do not extrapolate to all I/O
systems. The full storage-index integrity check is separate. The first
attempt terminated at a summary aggregation bug (text fields passed to
mean); corrected only aggregation and output location, then reran identical
queries/settings, using the result below. No change to model or test selection,
and this is not a second independent cohort.

| Mean of scene medians or scene means, indicated | Full compressed search | Certified selective, same code | Reduction |
|---|---:|---:|---:|
| Warm wall time (median) | 185.52 ms | 113.54 ms | 38.8% |
| Cold-advised wall time (median) | 200.62 ms | 129.61 ms | 35.4% |
| Returned suffix bytes (mean, both conditions) | 10,746,912 | 582,118 | 94.6% |
| Cold-advised process read_bytes (mean) | 10,749,952 | 1,189,248 | 88.9% |

Certified search made roughly 99 range requests per query on average versus one full read, so high-latency remote object storage may behave very differently; no network advantage has been demonstrated.

Scene-level cold-advised wall medians 202.58→135.93 and
198.66→123.29 ms. **All 72 ordered compressed Top10 comparisons**
(36 distinct queries, two conditions each) matched exactly within the
test tolerance, no discrepancies. Raw FP16 nearest top10 overlap is
69.31% (mean of scenes); raw vs compressed semantic P@10 is 44.38% vs
45.25%. Not original-FP16 exactness or universal semantic performance.
Numerical stability of the certificate remains conditional on the chosen
backend; these are CPU results.

The three full-scene coordinate tables allocate 10,716,288 and 10,777,536
bytes respectively, avoided by ROI-only readers. Separate warm-process
RSS sampling of one fixed query per mode and scene had mixed peak-increment
results (35.63→25.00 MB for the first scene; 10.47→18.14 MB for the second),
so no universal peak-RAM reduction is claimed. Full vs certified search
on the earlier tiny natural-image maps remained slower when selective,
consistent with fixed overhead dominating at small scale.

[Actual same-code query-level timings and counters](benchmarks/phase5-large-same-code.json).

## Interpretation

This extends the prior small-crop integration proof to independent
whole-scene features, both DINOv2 and an independently contrastively trained
CLIP encoder on natural images, and complements the previous DINOv3
and VisA industrial results. It supports a specific use case: compact
normalized dense feature storage with semantic quality near the raw
features, and selective queries for large indices under practical I/O
conditions. The benefit is **not** a faster full-map classifier or a
strict advantage over ordinary PQ in original nearest-neighbor recall.
Neither these experiments nor the Xarray/Dask adapter imply real external
adoption. The evidence supports further research; independent reproduction,
broader deployment and real domestic GPU validation remain important.

[Reproduction commands and dependencies](../scripts/validation_phase5/README.md).
