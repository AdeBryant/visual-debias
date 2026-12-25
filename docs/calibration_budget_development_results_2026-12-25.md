# Calibration crop-budget and fixed-effects development comparison — 2026-12-25

[Protocol](calibration_budget_development_protocol_v1.md) was locked
at `02fa0bff4bfb10693ecb288beace2ace8aeba555` before running.
DINOv3-B/16, same three training and four previously inspected aerial
validation scenes. All 14 distinct training crops encoded once and subsets
reused; field solver and masks unchanged; same 4,096 edge plus 144 diagonal
directed queries across methods on the four validation images. All gallery
candidate patches are valid target tokens; exact physical coordinates only
evaluate matches. This is a **development diagnostic**, not new independent
evidence.

| Correction | Edge exact % | Edge within one % | Diagonal exact % |
|---|---:|---:|---:|
| raw | 1.49 | 2.12 | 0.00 |
| blank | 43.43 | 48.41 | 10.42 |
| full14_pair | 64.75 | 71.78 | 44.44 |
| full14_pair_mean | 58.62 | 64.72 | 45.83 |
| full14_fixed_effects | 63.87 | 70.75 | 41.67 |
| full14_fixed_effects_mean | 58.64 | 64.75 | 45.14 |
| B9_pair | 81.23 | 88.87 | 73.61 |
| B9_pair_mean | 40.99 | 45.43 | 16.67 |
| B9_fixed_effects | 80.10 | 88.04 | 69.44 |
| B9_fixed_effects_mean | 43.33 | 47.92 | 20.14 |

| Fitted field | Crops/scene | Components | Field RMS | Relative residual | Fit seconds* |
|---|---:|---:|---:|---:|---:|
| full14_pair | 14 | 1 | 0.40916 | 0.21228 | 2.862 |
| full14_fixed_effects | 14 | 1 | 0.40741 | 0.21574 | 2.839 |
| B9_pair | 9 | 1 | 0.53124 | 0.18460 | 0.762 |
| B9_fixed_effects | 9 | 1 | 0.52307 | 0.18854 | 0.742 |

*Fit-only single observations, including aggregation/solve and mean
construction after features cached. Do not compare residuals across
differently weighted objectives as an efficacy score. Full14 pair field RMS
reproduced the prior field.

**Reduced-budget development screen passes**: B9 pair 81.23% vs full14 pair
64.75% (+16.48 pp), B9 mean 40.99% (+40.23 pp); all four validation images
improve vs full14. Both fields have one component. B9 uses 9 instead of 14
equal-sized calibration crops (35.7% fewer encoder forwards if run
separately). No measured encoder+fit resource claim yet. Fixed-effects
comparisons: B9 standard additive fixed-effects 80.10% versus pair 81.23%;
full14 fixed effects 63.87% versus pair 64.75%. This confirms the importance
of overlap-based additive estimation relative to the matched mean controls,
but does not show the original pair weighting uniquely drives the benefit.

The crop geometry changes with budget and field RMS grows .40916 → .53124.
Hence the large same-domain diagnostic difference is not a proven effect
of fewer crops or particular pair weighting. Before any independent claim,
freeze a newly selected natural-image cohort and evaluate B9 against full14,
same-budget matched mean, fixed effects, blank projection and amplitude-only
field controls (scale full14 to B9 RMS and vice versa; research controls only
if scale exceeds the public API strength range). Separately measure encoder
and fit cost under identical conditions for the two calibration layouts.
The previous official aerial test and both DIV2K cohorts remain unmodified.
No ground-truth labels or model weight uploads.

[Full aggregate result](../benchmarks/calibration_budget_development_v1_aggregates.json)
with all per-scene outcomes and hashes. Local SHA256
`b58598510ebe4022fc1d662afccfc73ba15b4a81a6b5792d211dcf752caea37f`.
Total elapsed 16.889 s including reused training encodings and evaluation,
not a separate-budget pipeline comparison.
