# Cross-domain natural-image confirmation — 2026-12-25

Protocol committed before image inspection at [78b74e4](https://github.com/AdeBryant/visual-debias/commit/78b74e4fe4981a3bba3e2724e9787c8ce517916f). Ten predetermined native high-resolution DIV2K validation images 0801,0811,…,0891, extracted by exact ZIP members with HTTP byte ranges and member CRC checks from [ETH original DIV2K archive](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip), [dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/). No target-domain field fitting, no image resizing, no learned target-domain head, no target labels used. Same frozen B/16 and same three aerial calibration images, source/target 768 square tiles from centered native 1488×768 horizontal or 768×1488 vertical rectangle, 720px separation and 3-token overlap. All ten images feasible; 11 directions total (one portrait supports both), 2816 directed queries, mean within image then mean across all 10. Exact overlap token correspondence used for evaluation only; unrestricted 2304-token target search. Calibrated graph RMS .409162, relative residual .212283 reproduced exactly. Reusable engineering API field max absolute difference vs original exact frozen research field 3.48e-9, no method change.

| Method | Exact macro | Within1 token | Same-content drift | Wrong-content control drift |
|---|---:|---:|---:|---:|
| Raw |15.64%|20.53%|.268465|.388501|
| Blank20 projection |44.34%|56.05%|**.131321**|.260883|
| BFD-pos |49.22%|62.38%|.159077|.286798|
| Matched-RMS BFD-pos |49.30%|62.42%|.158762|.286523|
| **Graph from aerial calibration** |**51.50%**|**66.66%**|.148102|.275254|
| Spatial shuffle equal RMS |5.70%|17.77%|.349374|.455510|

Paired exact differences vs matched RMS BFD per original image: 0, +7.03, −.78, +9.38, −.78, +.78, +1.95, 0, +.78, +3.71 pp. 6 wins, 2 ties, 2 losses. Mean +2.207pp meets predeclared ≥2pp transfer criterion and exceeds blank/raw. Stronger within1 advantage +4.24pp. Not every image improves, sample small; blank has lower absolute same-content drift but less exact retrieval. This is exact same-content across native tile views, not natural cross-instance semantic correspondence or downstream natural segmentation result. Wrong-content drift remains higher than same-content; no claim of formal collapse exclusion in arbitrary data.

**Outcome:** independent aerial and zero-calibration natural-image gates passed. This supports a scoped open-source product for tile-coordinate nuisance calibration and cross-tile feature retrieval, not broad removal of all spatial information. No further test tuning. The underlying method is an overlap-graph calibration simplification inspired by BFD and DVT; novelty relative to every possible method not asserted.

41 tests pass (core/optional integrations). Natural transfer run 15.64s including field re-fit/reference and encoder. Local SHA256 `122a29def6725cfed377762a3fa36feeb69a89419d4fb11ad1f45a5772a2bf1d`; all image data retained locally, no public redistribution.
