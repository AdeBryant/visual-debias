# Locked independent calibration-resource replication v1 — 2026-12-25

Freeze before downloading/inspecting any new target images, after the
[development screen](calibration_budget_development_results_2026-12-25.md)
passed. Do not reuse the official aerial test or two earlier DIV2K
confirmatory cohorts as new independent evidence.

New fixed arithmetic DIV2K validation IDs: 0803, 0813, 0823, 0833, 0843,
0853, 0863, 0873, 0883, 0893 (disjoint from earlier suffixes 1 and 6).
Download only these official ZIP members, verify CRC and SHA256, don't
redistribute. [Source, academic research only](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
Same native crop geometry and uniform directed 128 queries per feasible
orientation as prior locked replication, full gallery. Primary shift 45
(3-token overlap), secondary 40 (8-token) required report but does not rescue
primary failure. New target content never contributes to calibration.
No replacement of infeasible orientations/IDs, require ≥8 images for
a conclusive primary result.

Only DINOv3-B/16 exact local checkpoint SHA
`73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c`;
both calibration budgets same three established RGB train images, full14
A∪B and B9 layouts. Pair graph, its equal-RMS centered mean, standard
fixed-effects 1/m weighting and its own equal-RMS mean per budget; raw and
blank rank20. Additional amplitude controls scale the *field vectors*
of full14-pair to B9-pair RMS and vice versa. If stronger scaling exceeds
API's strength range, it remains a research control only; not a supported
user-facing strength. Same frozen subtraction, L2 normalization, no
target-dependent selection or fitting.

Primary practical screen: B9 pair connected, image-macro exact retrieval
not more than 2 pp below full14 pair, ≥2 pp above same-budget matched mean,
and at least as high as blank. Report the fixed-effects and amplitude
controls whether positive or negative. Even if pair weighting does not
beat fixed effects, the smaller calibration layout may be useful; do
not claim a unique new optimizer. No general registration, multi-gallery or
segmentation claim.

Measure actual resource cost before target scoring, with the same preloaded
model, GPU, in-memory three calibration RGBs and dtype, two warmup encodes.
Three separate 42/27-crop encode+original graph-fit pipelines, alternate order
(full14 then B9, B9 then full14, full14 then B9); sync before and after encoding
and fitting. Check fitted fields repeat parity. Measure each run's encode
and fit time, total and torch peak allocated GPU bytes (includes preloaded
weights, excludes CPU memory and reserved memory); report medians and
individual runs. No target inference speed claim. Fixed effects computed
after last timed run; not included in timings. To claim resource advantage
require B9 median total ≤80% of full14 (≥20% decrease), as well as primary
retrieval screen. If not, report why and narrow scope; no tuning on this
cohort. All data and source provenance, target hashes, exact/near1 counts,
image macro, per-image outcomes and resource repeats retained.
