# Locked independent same-backbone DVT comparison v1 — 2026-12-25

Freeze after development screen passed, before obtaining any target image.
[Development comparison](dvt_shared_backbone_development_results_2026-12-25.md)
verified actual author checkpoint on DINOv2-S. Goal: test whether
overlap-calibrated field holds up to a published trained denoiser on a
different encoder family and new scenes, not assert general DVT superiority.

New unused [academic DIV2K validation](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
IDs 0808, 0818, 0828, 0838, 0848, 0858, 0868, 0878, 0888, 0898.
Previously examined cohorts had ID suffixes 1, 6, 3, none overlap. Use exact
official HR archive members with CRC/SHA verification and no redistribution.
Never use this set for calibration, tuning or replacement of infeasible
images/orientations. ≥8 feasible images required.

Identical fixed checkpoint, pinned author source, timm, preprocessing,
DINOv2-S/14 518px native / 37×37 token grid, three RGB aerial training scenes
and {0,15,34}² nine calibration origins, as prior dev protocol.
Reproduce graph RMS. New natural target pairs center-native pixel crops
rounded down to 14-pixel grid, all feasible horizontal/vertical orientations,
34-token shift (3-token overlap) primary, 29-token shift (8-token overlap)
secondary. All real naturally white RGB target patches kept (not aerial
missing data mask); full target-gallery rank; deterministic up to 128
known true corresponding queries per direction (111 in 3-token case).
Same raw LayerNorm map for each mode, L2 after DVT; same normalized output
space for other variants. Author VOC denoiser checkpoint as before, trained
on different data/greater budget; no further training.

Arms raw, blank rank20, energy-matched mean, original overlap graph,
actual DVT, **analytic fixed-effects 1/m pair weighting** and its own
energy-matched mean (same 9-crop budget, no tuning). Additional fixed-effects
control is standard least squares; report without recasting as novel.
Actual graph-vs-fixed-effects comparison does not rescue failed primary.

Primary gate image-macro exact graph ≥2 pp over same-budget matched mean,
at least blank, and within 2 pp of published DVT or better, and ≥8 images.
Report all methods including fixed effects at both shifts, image-level
results and counts, as well as repeated synchronized postprocessing-only
latency under the previously defined shared protocol (resident raw tile).
If graph is comparable to DVT only on this narrow exact-content task, do
not infer general dense prediction or semantic matching performance.
If graph does not beat fixed-effects, do not claim graph's weighting
uniquely yields improvement. No selection by validation labels or
subsequent tuning; any alternate hypothesis requires new frozen data.
