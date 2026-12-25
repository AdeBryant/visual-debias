# Cached multi-tile gallery development diagnostic — 2026-12-25

[Protocol](cached_gallery_development_protocol_v1.md) locked on commit
`b0bc13ea94c3647a9fe0514416bc6bfac46b5fb9` before run; exact fresh anonymous
Windows clone passed 52 unit tests, including duplicate-positive and absent
identity fixtures. DINOv3-B, frozen aerial field, no newly accessed test
images, same three training scenes for threshold selection and four previously
inspected validation scenes. **Development-only**, not independent
generalization, not DISC21 or SSCD reproduction.

Sixteen validation query orientations, no skips. Small gallery 2,304 tokens,
large 16,128 tokens (7×), identical nested galleries and candidate geometry
for all corrected variants. Excluded identical encoding; any true occurrence
counts, not merely the paired tile. Validation queries: 2,304 positive
(2,160 single-positive and 144 multi-positive in large gallery),
1,024 near same-image absent, 1,024 farther same-image absent, 2,048
other-image absent. All group labels verified against full valid footprints.
Train-only thresholds raw .933043, blank .930004, matched mean .931967,
graph .932123; fixed for both nested galleries. All training large near-absent
FPR 4.95% (strict acceptance); do not imply that budget generalizes.

## Scene-macro on four seen validation scenes, %

| Variant | Gallery | Positive top1 | Correct & accepted | Wrong & accepted | Near same-image absent FPR | Far same-image absent FPR | Other-image absent FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | small | 0.13 | 0.00 | 2.73 | 2.15 | 2.05 | 0.05 |
| raw | large | 0.09 | 0.00 | 19.40 | 13.67 | 8.50 | 1.51 |
| blank | small | 54.12 | 2.26 | 1.48 | 2.25 | 2.25 | 0.00 |
| blank | large | 30.47 | 1.48 | 16.23 | 16.70 | 13.57 | 0.78 |
| matched_mean | small | 65.89 | 13.37 | 2.00 | 2.25 | 0.78 | 0.00 |
| matched_mean | large | 46.88 | 13.41 | 13.76 | 16.31 | 10.55 | 0.63 |
| graph | small | 69.10 | 9.90 | 1.09 | 0.88 | 0.59 | 0.00 |
| graph | large | 46.27 | 9.46 | 14.58 | 13.96 | 7.42 | 0.49 |

Per-scene large-gallery comparison, %:

| Validation image | Equal-RMS mean top1 | Graph top1 | Mean correct & accepted | Graph correct & accepted |
|---|---:|---:|---:|---:|
| 22978945_15 | 59.90 | 57.29 | 15.63 | 7.47 |
| 23429155_15 | 51.22 | 36.46 | 32.64 | 20.66 |
| 23579050_15 | 51.39 | 58.51 | 0.35 | 0.35 |
| 23728930_15 | 25.00 | 32.81 | 5.03 | 9.38 |

Graph small-gallery top1 69.10% versus matched mean 65.89% (+3.21 pp),
consistent with its narrow paired-tile utility, but large-gallery rank1
46.27% versus 46.88% (-0.61 pp), and accepted correct 9.46% versus 13.41%
(-3.95 pp). The large-gallery 13.96% near same-image false acceptance rate
exceeds the 10% diagnostic cap. **Both pre-frozen operational gates fail.**
Raw/blank baselines not competitive on retrieval but low unrelated-image
FPR alone can be misleading. With graph, 51.00% of positive queries rank
a wrong coordinate in the original source image, 2.73% a different image;
multi-positive top1 81.94%, single-positive 43.89%. Most errors arise from
same-scene distractor coordinates, not cross-image decoys. Multiple true
occurrences were credited, so this is not a labeling artifact. The tiny
test has scene-clustered observations and does not estimate operational FPR.

Conclusion: no evidence that narrow-pair gain automatically scales to
multi-tile automatic retrieval; no new independent large-gallery acquisition
is warranted on this evidence. Retain the useful paired-tile feature
consistency and memory-bounded tooling, and evaluate an independent
calibration-resource or stronger-baseline hypothesis before broadening.
Do not change acceptance score or threshold using these validation images
and rename it confirmation. A future approach must be genuinely distinct
and evaluated on fresh, pre-frozen scenes.

[Full aggregate record](../benchmarks/cached_gallery_development_v1_aggregates.json)
includes per-scene/group metrics, hashes, all arms and resource counts.
Local result SHA256 `6d7af0830822f12857144ef93697fd5c89245fbccddb76e88d18dfc981ece051`.
Elapsed 25.404 s including encoder, graph/mean application, score matrices,
grading and Python overhead on RTX4080 SUPER; not deployment latency.

Reproduction using authorized local assets and the earlier train/validation
hash manifests (never use the official test):
```bash
python -m scripts.probe_cached_gallery --data /data/aerial --prior /results/tile-confirmatory-test-v1.json --dev-prior /results/tile-consistency-v1.json --field /fields/confirmed-aerial-b-field-v1.npz --weights /models/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --dinov3-repo /source/dinov3 --output gallery-development.json
```
Prior result file is used only to verify training-image hashes and field RMS;
the script does not load test image files or use their metrics for ranking.
