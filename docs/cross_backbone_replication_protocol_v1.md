# Frozen cross-backbone replication v1 (2026-12-25)

Freeze before downloading or inspecting the complementary DIV2K images.
Primary: separately calibrated DINOv3-S/16, 768px tiles, exact patch retrieval
at 45-token (720px) shift / 3-token overlap, zero target calibration.
Secondary: DINOv3-B/16 replication at the same shift, both models at 40-token
(640px) shift / 8-token overlap. These are within DINOv3 only, not a new family.

Academic research data from [official DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
Selected by fixed arithmetic step: 0806, 0816, 0826, 0836, 0846, 0856,
0866, 0876, 0886, 0896. None were in previous DIV2K pilot (0801…0891 step 10).
Check archive CRC, sizes, SHA-256; do not redistribute images. No replacement
of infeasible orientations or images. Shared fixed crop geometry:
native center, rounded down to 16px grid; all feasible horizontal/vertical
orientations at each of the two offsets. Full candidate tile, uniform
128 known corresponding patch queries per direction; no GT candidate pruning,
no translation prior used for retrieval. Geometry is used to define queries and
score the correspondence only, not to rank candidates.

For each checkpoint re-fit graph and equal-RMS centered position mean
on exactly the three aerial training scenes and old A/B calibration layouts
(14 distinct native tiles per scene, valid RGB mask), no target fitting or
class labels. Same fixed full-strength subtraction then unit normalization.
Controls raw, blank rank20, matched RMS mean; all share cache, query count,
preprocessing and CUDA float32 ranking. Both checkpoint digests specified in
script. Prior graph B calibration RMS must match; S field newly fit from RGB.
No change to method hyperparameters or thresholds between evaluated scenes.

Primary S45 gate: graph improves image-macro exact by ≥2 percentage points
over equal-RMS mean, wins > half of feasible images, does not lose >2 points
versus blank projection. Report exact and within-one-grid retrieval with scene
macro, per-image scores, counts, drift of true/wrong patches, all planned
secondary metrics regardless of outcome. ≥8 feasible images needed; if less,
inconclusive without substitution. B or secondary success does not rescue
failed primary. This is a complementary-image fixed-protocol replication, not
semantic correspondence, reliable blind registration or known-origin
segmentation; no post-test tuning. Only valid for the two specific encoders
and this native tile grid. Store only aggregate measurements and code.
