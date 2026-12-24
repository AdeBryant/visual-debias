# Initial real-data baseline (2026-12-24)

**Evidence:** real official SPair-71k validation split, frozen DINOv3-S/16. A development diagnostic, not an official published PCK comparison or a new method. Test split unused.

## Locked protocol

- Data archive from [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/), 226961117 bytes; SHA-256 `d145eebe4d7d02ff0b9e2746dd3d72cfcb872df0dcfd6f3227576eb594408809`. Validated 5384 validation annotations, 322 referenced JPEGs, Windows-portable filenames.
- Independently obtained DINOv3 ViT-S/16 checkpoint hash `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`, source commit `6876159a11b4df116f30f667f8c9888617df0751`.
- Code `3cc1cf7be9c149d2cde048e860fc4dd37ce8f917`, RTX 4080 SUPER 16 GB, PyTorch 2.3.1 / CUDA 12.1, fp32 encoder, float64 projection, no autocast/TF32.
- Deterministically stratified validation subset, seed 20261224, 12 pairs per category, 18 categories, 216 distinct pairs, 250 unique category-qualified images, 1566 query keypoints; 768x768 square resize; patch-center ranking by cosine similarity. Raw versus normalized-black SVD rank 20; numerical rank 384.
- Success means at least one of top-k token centers lies within 0.10 times the max dimension of target bbox in original pixels. Pair mean (balanced categories); **not** INSID3's interpolated/softargmax official PCK. Error is mean across pairs of the per-pair mean top-one Euclidean pixel error. Trap is a *strict* wrong-coordinate diagnostic: eligible if true target is farther than one target token spacing plus tolerance from the source's mapped normalized coordinate, then wrong top-one matches within the token radius count as traps. Query-based denominator separate from pair-mean hits.
- First 256-resolution, 18-pair smoke completed: top-1 27.16% → 30.57%; top-5 61.08% → 63.14%. It is a pipeline check only, overlaps the larger subset, not independent confirmation.

## 768-resolution results

| Metric | Raw | Fixed blank-SVD | Difference |
|---|---:|---:|---:|
| Pair-mean top-1 | 47.1210% | 49.1373% | +2.0163 pp |
| Pair-mean top-5 | 59.8661% | 65.5950% | +5.7289 pp |
| Grid oracle | 100.0000% | 100.0000% | 0 pp |
| Mean top-1 pixel error | 83.1413 | 68.5664 | -14.5749 |
| Strict coordinate traps (1379 eligible queries) | 9 (0.6526%) | 5 (0.3626%) | -4 |
| Min projected feature residual norm | — | 0.7254 | non-collapsed |

Pair-level top-1 improved on 58, tied on 98, worsened on 60. Category top-1 changes are heterogeneous: boat +29.17 pp, cow +14.95 pp, aeroplane +10.71 pp; TV/monitor -17.20 pp, sheep -7.37 pp, car -6.38 pp. Small subsets (12 pairs/category) and recurring images make these exploratory, not independent category-level statistics.

A ground-truth oracle selecting the better raw/debiased arm independently for each pair would reach 54.14% top-1, compared to fixed 49.14%. This is an unattainable comparator without labels; not a deployable gate, not a new algorithm. Top-5 minus top-1 after fixed correction is 16.46 points with a perfect grid oracle for these points. Candidate ranking remains a substantial bottleneck. The strict trap metric counts few events; this does NOT rule out other spatial biases, but it also does not justify a blanket claim that all remaining errors arise from positional bias.

## Decision

Baseline correction helps on average, but is not uniformly beneficial. Before fitting a new correction or claiming novelty, verify residual-error attribution, frequency/geometry retention, and stronger competing adaptive approaches. Treat single-pass controllable correction as a hypothesis. If the residual effect is not specifically related to irrelevant coordinates, pivot away from stronger debiasing toward a justified retrieval/ranking or geometry-preserving method. No test-set tuning, no claim of statistical significance, no official benchmark comparison from this pilot.

Local result JSON SHA-256 `4438f0abb8bb41828c47135ec0a0acf99ceed0065b40c7909c07fbeb261fef7a`. Only aggregate statistics and protocol are included here; no images, checkpoint, feature caches, upstream source or dataset copies.
