# Independent calibration-resource replication — 2026-12-25

**Primary retrieval and separate calibration-cost gates both passed.**
[Protocol](calibration_resource_replication_protocol_v1.md) frozen at
`bf1f266601734e58c7125bb2ac6514c03325989b`, before the new target images
were fetched. All ten third-cohort DIV2K images verified against the result
SHA-256, disjoint IDs from both prior natural-image experiments. Interrupted
range download was resumed with CRC verification. Same frozen DINOv3-B/16 and
three aerial calibration images as before; no target-domain fitting; separate
9- and 14-crop budgets. Both masked position graphs connected. Thirteen primary
orientations (3,328 directed queries) and fourteen secondary (3,584 queries),
10/10 feasible images at both shifts. Equal full-target galleries and same
queries for all variants.

### Image-macro exact and within-one-token retrieval %

| Variant | 45 shift / 3 overlap exact | Within 1 | 40 shift / 8 overlap exact | Within 1 |
|---|---:|---:|---:|---:|
| raw | 14.71 | 19.38 | 24.39 | 31.07 |
| blank | 45.14 | 58.36 | 66.89 | 77.07 |
| full14_pair | 49.02 | 63.87 | 61.52 | 70.57 |
| full14_pair_mean | 48.24 | 61.39 | 64.14 | 73.96 |
| full14_fixed_effects | 49.96 | 64.49 | 62.34 | 71.54 |
| full14_fixed_effects_mean | 48.18 | 61.43 | 64.39 | 74.18 |
| B9_pair | 64.34 | 83.05 | 23.61 | 30.31 |
| B9_pair_mean | 40.92 | 52.81 | 46.95 | 57.29 |
| B9_fixed_effects | 62.75 | 81.37 | 24.88 | 32.07 |
| B9_fixed_effects_mean | 41.89 | 53.85 | 48.34 | 58.75 |
| full14_pair_at_B9_rms | 43.50 | 58.83 | 47.15 | 56.09 |
| B9_pair_at_full14_rms | 58.91 | 77.64 | 37.64 | 45.70 |

B9 pair 64.34% vs full14 pair 49.02% (+15.31 pp), 10/10 image wins,
same-budget matched mean 40.92% (+23.42 pp), blank 45.14% (+19.20 pp).
Descriptive image-level bootstrap (10,000 resamples, seed 20261225),
B9 minus full14 +11.88 to +18.63 pp. Standard B9 fixed-effects is close at
62.75%; full14 fixed effects 49.96%. This does **not** establish a novel
optimizer. The more economical **connected calibration layout** under the
tested setting is the important result. B9 at full14's amplitude still
58.91% vs 49.02%; full14 scaled to B9 amplitude 43.50%. Amplitude alone
does not explain the narrow-overlap advantage, but layout is not causally
isolated from other differences.

**Important boundary:** B9 falls to 23.61% at the secondary 8-token overlap,
slightly below even raw 24.39% and far below blank 66.89%.
Do not switch all layouts to B9 or claim general-purpose debiasing. The
practical finding is a *specialized calibration recipe for 3-token overlap*
on the tested encoder/grid, not universality. Primary results cannot rescue
the failed wider overlap. An automatic layout selector has not been validated.
Existing frozen tests and this cohort must not become tuning sets.

### Actual separate calibration timing

RTX4080 SUPER, DINOv3-B/16 preloaded, same three in-memory training RGBs,
two warmup encodes, three alternating repeats per layout. Synchronize CUDA
at boundaries, verify repeated field vector parity. Times median in seconds.
Full14 and B9 original pair solvers; fixed effects comparators were excluded
from timed runs.

| Layout | Separate encodes | Encoder (s) | Fit (s) | Encoder+fit (s) | Peak GPU allocated (MiB) |
|---|---:|---:|---:|---:|---:|
| full14 | 42 | 1.964 | 2.795 | 4.761 | 425.95 |
| B9 | 27 | 1.261 | 0.734 | 1.997 | 425.95 |

Median 4.761 → 1.997 s, **58.05% less calibration time**, 35.71% fewer
encoder forwards. Peak GPU allocated memory is the same (includes resident
backbone); no CPU peak-memory claim or whole deployed inference claim.
All individual repetitions, image scores, controls, hashes and fields'
component/RMS statistics in [aggregate JSON](../benchmarks/calibration_resource_replication_v1_aggregates.json).
Elapsed whole offline run 41.912 s excluding data acquisition, including
all separate timing repeats and extra comparator fits and target scoring.

The narrow-overlap quality and measured calibration-resource result meet
both pre-specified gates. They are not a substitute for a new backbone
family or a verified downstream segmentation/registration/multi-gallery
application. Do not expand claims due to this success.

Local aggregate result SHA-256
`cc11d4ed9837924b0704629ac91c8a6088772171264a519816255327056903aa`.
No images, model weights, raw features, or unlicensed third-party code
redistributed.
