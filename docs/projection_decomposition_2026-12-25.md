# Projection removal vs renormalization, 2026-12-25

Locked 216 development pairs, 250 unique photos, 1566 query keypoints; same DINOv3-S/16, 768px, rank20 black basis, same feature preprocessing and scoring. Raw and full pair-mean hit rates match the original baseline exactly. No access to the disjoint validation subset or official test. Label use for evaluation and fixed true-vs-decoy margin diagnosis only.

Let q,t denote unit features; U is the orthogonal basis, q_parallel=qU, q_perp=q-(qU)U^T. R=<q_perp,t_perp>, P=<q_parallel,t_parallel>, d=||q_perp|| ||t_perp||. Verify R+P=raw and squared residual norm plus removed energy equals 1. Raw=R+P; removal only=R; reweight only=(R+P)/d; full=R/d. Noncosine arms are diagnostics only. Keep the query norm factor in Gaussian soft expectation (fixed temperature .04, sigma7). A constant query factor does not affect discrete ranks.

Controls: fixed-seed Gaussian QR orthogonal random rank-20 deletion, with full and unnormalized scoring; shuffle actual target residual norms deterministically once per category-qualified image, preserving the norm distribution but breaking correspondence with individual candidates. The query norm and numerator remain intact. Random equal-rank is not energy matched.

| Arm | Pair-mean Top-1 | Query micro Top-1 | Pair-mean Top-5 | Mean pixel error |
|---|---:|---:|---:|---:|
| raw | 47.12% | 53.51% | 59.87% | 83.14 |
| removal only | 47.48% | 51.15% | 64.09% | 68.49 |
| reweight only | 44.02% | 50.57% | 57.79% | 90.32 |
| full | 49.14% | 52.17% | 65.59% | 68.57 |
| random removal only | 45.85% | 52.55% | 59.61% | 83.75 |
| random full | 46.20% | 52.81% | 59.92% | 84.41 |
| shuffle full norm | 41.64% | 44.64% | 68.54% | 74.54 |
| shuffle raw norm | 41.96% | 47.32% | 62.66% | 87.25 |

Gaussian soft pair-mean: raw47.37%, remove47.03%, reweight44.32%, full48.82%, random-remove46.19%, random-full46.35%, shuffled-full42.49%, shuffled-raw42.99%. No independent statistical significance claim. Higher Top-5 with shuffled norms does not imply a usable selector; its Top-1 strongly deteriorates.

Removed squared unit-feature energy over all patches of 250 unique development images (not pair weighted): blank mean 18.04%, median 17.43%, quartiles 11.53%/23.81%; seeded random mean 5.69%, median5.54%, quartiles4.50%/6.72%. Equal rank is not comparable removed energy, so a random control's lower matching performance does not prove positional specificity.

## Fixed raw-vs-full decision flips

Keep the same correct candidate and wrong candidate (the raw/full respective rank-one winners), compute each score difference correct minus wrong, without selecting different argmax tokens for each margin. 103 fixes, 124 harms:

| Mean correct-minus-wrong score difference | Fixes | Harms |
|---|---:|---:|
| Raw | -0.027675 | +0.023204 |
| Deleted-subspace contribution P | -0.047249 | +0.035143 |
| Remove-only R | +0.019574 | -0.011938 |
| Full normalized | +0.020823 | -0.015827 |

Among 103 fixes, R alone prefers the fixed correct candidate on 77 and reaches a correct rank-one for 68; reweight alone prefers correct on 13, correct rank-one 14. Among 124 harms, R alone prefers the raw correct candidate on 31, correct rank-one 34; reweight alone prefers correct on 104, correct rank-one 89. Both beneficial and harmful flips are strongly associated with the removed numerator, not explained by candidate residual norm division alone. True norm assignment nevertheless matters for ranking, because shuffling it makes top-one markedly worse, and full outperforms removal-only on original primary pair mean. Does not establish that individual projected directions are exclusively positional; they may carry real semantics.

## Next gate, predeclared before labels

Contrast the targeted basis and random deletion at equal **approximate removed energy** in addition to equal rank.
1. A partial target projection strength calculated using only unlabeled pooled energy means: s=1-sqrt(1-E_random/E_blank), around .173, so the expected removed squared energy E_blank*(2s-s²) matches this seeded random rank20 control. Both operate in 20 dimensions, but partial projection is not orthogonal deletion; report the distinction.
2. A seeded random orthogonal rank around 69 (384 x .1804), with observed mean energy recorded and compared, not adjusted based on accuracy; random rank itself changes dimensionality, so complementary not identical to control 1. If exact unlabeled energy calibration is needed, select nearest random rank solely by mean energy, then freeze before scoring.
3. Compare only a small fixed set using the original matching and geometry probes; seek a directed numerator mechanism rather than generic score rescaling. If the targeted directions have no stable benefit over equal-energy controls, stop claiming coordinate-specific value; if they do, identify which directional contributions produce *both* good and harmful flips while preserving geometry. Neither random comparison nor energy specificity proves cause of position unless independently measured. Consider the [DVT ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf) and [Does Where Matter?](https://arxiv.org/html/2612.31437v1) precedents when designing a real differentiator.

Source result local SHA256 `65f2ee53c6b4db3e079f890d4e17592d7f196feb6294a883814dc92677893c3e`. No weights/images/feature arrays in repo.

## Engineering benchmark learned from a funded project

[HUST announcement](https://news.hust.edu.cn/info/1004/59339.htm) confirms DOMINO was a first-batch 2026 Golden Seed key-level project. Its [evaluation README §1.3](https://github.com/H-EmbodVis/DOMINO#13-policy-evaluation) defines canonical fixed episode manifests and logs rejected cases for paired comparison. We already freeze image-pair IDs and archive/checkpoint hashes; next engineering stage should turn this into a unified manifest-driven CLI with machine-readable rejection log/config, reproducible comparative metrics, explicit dataset protocol validation, and a clean small synthetic smoke example no third-party weights needed. DOMINO's data scale and academic recognition are not minimum funding requirements; this is a concrete reproducibility artifact comparator, not a size or funding threshold.
