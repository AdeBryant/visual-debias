# Development-only calibration-resource and fixed-effects comparator v1

Freeze before running, after cached-gallery diagnostic failed. No new gallery
data and no reuse of the two DIV2K subsets/official aerial test for tuning.
Use only the three established aerial training scenes and four previously
inspected validation scenes. DINOv3-B/16 native 768 pixels, 48×48 tokens.
No labels. Same RGB masks and source hashes as previous results.

Two calibration budgets, same sample scenes: A∪B 14 distinct crops versus
B-only 9 crops. The latter is geometry-connected on unmasked 93×93 canvas,
but check actual mask-specific connected component count. Encode all 14
training origins once per image and reuse subsets (no comparative wall-clock
training/encoder claim). Nine versus fourteen implies 35.7% fewer equal-sized
calibration encodes for an actual separate run, not necessarily a measured
end-to-end improvement. No three-crop recipe here because its long-range
calibration efficacy is unknown.

For each budget compare original per-observed-pair weighting against the
analytic standard additive fixed-effects objective after eliminating the
content mean: weight each pair observation by 1 / local number of valid
observations of the same global patch (see comparator_scope). Same
connected-component zero-mean solve, same unit normalization and full
strength. Each field has its own centered calibration mean with equal RMS on
the same crop budget. Blank rank20 and raw shared controls. This comparator
is standard least squares, not a proposed invention. Assert original
full14 field RMS reproduces previous fit. Report actual components, residual
and per-fit time (not entire workflow); residuals from differently weighted
objectives not directly comparable.

Evaluate each of four previously inspected validation images on **all**
four directed horizontal/vertical overlapping pairs in D layout (the
four unordered edge pairs, each scored both directions), and report the
two unordered diagonals separately. Uniform deterministic up to 128 valid
physical matching patch queries per direction, ranking full valid target
tile without coordinate restriction. Identical crops, queries, gallery,
precision across all arms. Report exact, within-one-grid and counts at
image-macro; show all score arms. These observations are diagnostic only.

Pre-specified screen for new independent resource replication: reduced B9
original graph must be connected, within 2 pp exact edge retrieval of full14
graph, and ≥2 pp above its matched-B9 mean. Otherwise do not claim that
reduced calibration budget preserves performance. Regardless of whether
this screen succeeds, report fixed-effects weighting side-by-side; if it
matches or beats original do not attribute gains to the original pair
weighting as a unique contribution. Any promising outcome needs a new
pre-frozen independent cohort, strong baseline and actual measured
encoder+fit resource cost. No hyperparameter sweep.
