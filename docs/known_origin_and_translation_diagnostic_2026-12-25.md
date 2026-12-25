# Known-origin mosaic versus feature-only translation recovery — 2026-12-25

## Known-origin building segmentation (post-hoc audit)

The previously frozen Massachusetts Buildings evaluation already ran the 2×2
factorial on **exactly the same cached tile embeddings**: separate, equal-budget
per-arm logistic classifiers fitted on the same 4,352 labeled training patches
from three training images; four 768px tiles with 48×48 token grids, native 16px
patches, 3-token overlap per edge (layout D). Ten official test scenes had
already been examined. This is a post-hoc audit of that result, not a new
held-out experiment. Scene-macro percentage IoU:

| Correction | Weighting | Layout A | Layout C | Layout D | D seam |
|---|---|---:|---:|---:|---:|
| raw | uniform | 38.950 | 38.894 | 38.648 | 40.105 |
| raw | tapered | 38.819 | 38.792 | 38.574 | 39.649 |
| graph | uniform | 38.989 | 38.887 | 38.868 | 39.921 |
| graph | tapered | 38.947 | 38.909 | 38.776 | 39.630 |
| matched-RMS calibration mean | uniform | 38.440 | 38.331 | 38.248 | 39.503 |
| blank projection | uniform | 38.856 | 38.795 | 38.691 | 40.208 |

At fixed uniform weighting correction +0.220 points overall but -0.184 seam;
at fixed taper +0.202 overall but -0.019 seam. No persuasive downstream gain.
The original results did not save confusion counts for disjoint interior masks,
so interior IoU cannot be recovered by subtracting averaged IoU. Aggregation-only
memory scaling is documented separately in
[striped mosaic](striped_mosaic_2026-12-25.md); it benefits both raw and corrected
embeddings, not evidence of semantic efficacy. Do not claim improved known-origin
segmentation or seams; do not spend on another segmentation dataset on this
evidence alone.

## Feature-only translation diagnostic

A distinct question: when the two **feature arrays** survive but their relative
origin is missing, can reciprocal nearest-neighbor patch matches vote for the
relative integer translation without seeing a candidate offset list, overlap
region, labels, or original pixels? Plain RGB overlap is often enough when
original images remain available; this narrower setting is complementary,
not a replacement for general image registration.

Executed `scripts/diagnose_feature_translation.py` on the same previously
examined 10 aerial test images. This is **exploratory**, not independent evidence.
Reused the verified frozen DINOv3-B model and aerial graph field, fitted
matched-RMS mean on the identical three training scenes, blank rank20.
Extracted the same 4 tiles per image once, all 6 unordered pairs (40 edge,
20 diagonal), all valid patch descriptors, no coordinates beyond local patch
indices, no GT overlap filtering. Raw, blank, matched mean, graph all use
identical reciprocal cosine nearest-neighbor votes. Peak is histogram mode
across all integer displacements. Fixed before evaluation: accept only if peak
has ≥4 votes and is ≥2× runner-up. Nine ordered consecutive-image top-left tile
pairs serve as **nominal** different-image negatives; spatial disjointness has
not been independently verified by geolocation. They are not an operational
false-positive estimate. No threshold fitting.

| Variant | Edge top1 /40 | Edge accepted correct /40 | Edge accepted wrong /40 | Diagonal top1 /20 | Diagonal accepted correct /20 | Diagonal accepted wrong /20 | Nominal negatives accepted /9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 0 | 0 | 1 | 0 | 0 | 1 | 2 |
| blank | 39 | 36 | 0 | 0 | 0 | 1 | 0 |
| matched mean | 39 | 39 | 0 | 2 | 2 | 2 | 0 |
| graph | 40 | 39 | 0 | 3 | 1 | 0 | 1 |

Strong evidence of position effects in this diagnostic versus raw, but **no
clear advantage over matched mean for translation recovery at the frozen gate**.
Graph improves top1 only two pairs overall, and accepts one fewer correct pair.
Diagonal overlaps have just nine shared patches, so failure is not surprising.
One graph nominal negative was accepted with only six matching votes.
Do not package this as reliable blind registration or claim a downstream win.
Future confirmatory offset evaluation requires newly selected independent
images, spatially disjoint no-overlap negatives, preset offsets and coverage-risk
criteria; prioritise the already-validated fine-grained feature retrieval and
its portability before further translation development.

Execution: Windows RTX 4080 SUPER, DINOv3-B/16, frozen float32 encoder (TF32
off); 11.464 s including model initialisation, calibration-mean reconstruction
and CUDA diagnostic, not an end-to-end deployment benchmark.
Local aggregate result SHA256
`963e8c784840bac4de0aa8647d6299baa5bdd8f45ccc708fd8c40012efb32439`.
Original imagery, labels and model checkpoint not redistributed.
