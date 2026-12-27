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
