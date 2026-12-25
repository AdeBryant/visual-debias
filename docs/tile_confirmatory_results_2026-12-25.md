# Independent aerial confirmation, frozen protocol passed — 2026-12-25

Protocol locked in commit [95a1aee](https://github.com/AdeBryant/visual-debias/commit/95a1aee9ad64fcd87e58d3962512dea9664d298d) before downloading/opening official 10 test images/masks. Downloaded exact 10 author-hosted TIFF pairs. No modification to field fit, data, selection, inference, heads or thresholds. Same 3 train scenes, 14 calibration tiles each, 4-tile low-overlap D, all 2304 target tokens, exact co-registered ground truth only used for evaluation. 292 samples per scene ×10=2920 queries (dependent within scenes). No SPair holdout opened.

## Frozen primary endpoint and guard

| Method | Exact D overlap match | Within1 token | Building IoU (D) | D seam IoU | D overlap drift |
|---|---:|---:|---:|---:|---:|
| Raw uniform |1.64%|1.85%|38.65%|40.11%|.28570|
| Blank projection20 |42.47%|47.74%|38.69%|40.21%|.10764|
| BFD-pos |61.06%|67.36%|38.25%|39.50%|.09029|
| Matched-RMS BFD-pos |61.10%|67.33%|38.25%|39.50%|.09024|
| **Graph overlap field** |**65.68%**|**72.84%**|**38.87%**|39.92%|.08987|
| Equal-RMS shuffle |1.16%|2.77%|38.48%|39.66%|.37038|

Per-scene graph vs matched BFD exact (%): 58.90/59.59, 67.81/56.51, 62.67/60.27, 67.81/68.15, 72.26/68.84, 79.11/74.66, 63.70/55.82, 58.56/54.11, 64.38/54.79, 61.64/58.22. Mean paired gain **4.589pp**, 8/10 wins; descriptive scene-paired bootstrap (20,000 draws seed20261225 over the ten differences, not keypoint IID) percentile interval +2.36..+6.95pp. **Predeclared primary pass** ≥2pp and ≥7/10 scenes. Building IoU 38.87 vs raw38.65, blank38.69, matched BFD38.25; all within predeclared one-point guard. Wrong cell offset drift (A vs C, separate diagnostic) .15518 vs raw .15250, no collapse. Seam IoU graph 39.92 vs raw40.11 and blank40.21: no seam-IoU superiority claim. These ten images are one regional dataset; cannot infer universal population confidence.

One-scene calibration secondary, matched RMS:
- Scene0 graph62.40 vs BFD40.68 (+21.72pp)
- Scene1 graph58.18 vs BFD54.93 (+3.25pp)
- Scene2 graph52.71 vs BFD46.23 (+6.48pp)
Mean graph57.76 vs BFD47.28, +10.48pp across the three fixed calibrators; no selecting scene0 after test. Downstream D IoU graph38.77/38.79/38.69 vs matched BFD37.83/38.28/37.27. This is the more compelling calibration-scarce value.

## Decision

**Confirmed on an official independent split with frozen methods.** This meets the defined aerial application gate, not a blanket claim of general spatial debiasing superiority or funding-ready open source. Establish cross-domain transfer on native high-resolution natural images under separately frozen protocol; do not tune based on either test. Package a model-agnostic API/CLI for user-provided tile feature maps, explicit gauge, no bundled third-party assets, serialized provenance with strict compatibility, calibration-only fitting, strength control, overlap audit and optional stitching. Real application evidence is coordinate-unknown same-content cross-tile retrieval and overlap consistency at low overlap, *not* large segmentation accuracy or unique wall-clock speedup. Compare technical viability against similar open source and 2026 fund criteria before declaring Gold Seed level. Public release/OSI license and GitLink sync need owner review later.

Full run 175.81s (all repeated arms, training and 10 test scenes, not a comparative wall-clock benchmark), 36 unit tests previously verified. Local aggregate SHA256 `95aef2a8511147f2e6481ce0b25118219a2f02f75b010947504e5e4b3e60b8ab`. No images, annotations, embeddings or fields in repository.
