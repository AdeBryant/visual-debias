# Development gate: cached multi-tile search and absent-query rejection (v1)

Frozen diagnostic design 2026-12-25 before running the new comparison. **Not
a new independent test:** Massachusetts Buildings three training scenes and
four previously inspected validation scenes only. Ten official test scenes,
both DIV2K confirmatory subsets, and SPair holdout remain sealed. Data from
[Mnih, 2013](https://www.cs.toronto.edu/~vmnih/data/), existing local RGB
files verified against prior SHA256; no labels needed. No raw features or
images redistributed.

## Task and candidate pools

DINOv3-B/16, native 768px crops, same 48×48 patch arrays, 93×93-token image
extent, valid white mask. Reuse frozen graph field from same three aerial
train images, reconstruct equal-RMS mean from exact old CAL, blank rank20.
Encode each distinct D-layout tile once; raw, blank, matched mean, graph
share the embeddings before correction. No new modeling. For every scene,
each of four corner tiles becomes a query encoding. Its horizontal opposing
corner is the primary gallery (3-token overlap). Large gallery begins with
the identical primary tile, adds the remaining two corners of the same
image, then all four corners from the next cyclic scene in the same split.
No exact query tile encoding may enter the gallery. Another cyclic scene
(next-next, distinct) yields truly absent queries within this experimental
gallery. Spatial disjointness of differing aerial image filenames is not
independently geolocated; source identity is the operational ground truth.

Physical key (image ID, global row, col) assigns **all eligible occurrences**
of a target coordinate positive on evaluator side only. Rank scores are
plain feature cosine, without coordinates/source IDs or oracle de-duplication.
Each query origin includes:
- 0: all valid primary-overlap positive tokens (thus present in both pools).
- 1: up to 64 valid same-image absent positions within 4 tokens Manhattan
  distance of the union of valid gallery footprints.
- 2: up to 64 valid same-image absent positions farther away.
- 3: up to 128 valid positions from the absent image's same-origin tile.
Selections deterministic evenly spaced in sorted row-major index. Geometry
defines queries, not ranking; skip unfeasible orientations with empty groups
and report them; no substitution.

## Rejection and grading

Use max cosine as acceptance score, no score normalization or rank mixing.
Separate scalar threshold for each feature variant, fit on the **training
cohort only**, large gallery only. Set threshold to maximum of three absence
groups' empirical 95th percentile order statistics; accept strictly greater.
One threshold unchanged on both nested galleries and validation. Pixel
neighbors are correlated; this is an experimental 5% budget, not a
confidence-bound guarantee. No test threshold tuning.

Report counts, positive-only Top1 any true occurrence, correct-and-accepted
fraction of all positives, wrong-but-accepted fraction, wrong top1
same/different-image, each of the three absence false-accept fractions.
Separate single versus multi-positive strata and raw top-two score margins
(an oracle dedup margin is not deployable); report true and false maximum
cosine means. Report per source scene and macro across scenes; counts summed.
No precision extrapolation to real workloads with unknown prevalence.
Same four methods/pools/queries; exact search is a diagnostic, not a scalable
ANN timing benchmark.

Decision for subsequent fresh independent confirmation (development only):
graph large-pool positive rank1 must beat both matched mean and blank by at
least 2 percentage points. To claim an automatic-retrieval lead, also require
correct-and-accepted at least 2 pp above both, no absence group's FPR worse
than the better baseline by more than 2 pp and each ≤10% in development.
Report all negative outcomes; if only rank passes, retain rank-only benefit
and do not claim practical abstaining reliability. If neither passes, do not
spend on new large gallery data until a distinct hypothesis is warranted.
These are design screening thresholds, not significance or deployment guarantees.

Primary precedents for the evaluation idea, not comparable tasks/scores:
[DISC21](https://proceedings.mlr.press/v176/papakipos22a.html) explicitly
includes queries without database matches; [SSCD](https://github.com/facebookresearch/sscd-copy-detection/blob/main/README.md)
distinguishes retrieval ranking from confidence normalization. This pilot
does not replicate either method or download their datasets.
