# Local relative-geometry candidate gate — 2026-12-25

## Frozen mechanism / controls

A separate hypothesis from feature deletion or score ranking: local relative affine compatibility may disambiguate candidates from two complementary maps. Dense source lattice; candidate target locations in token units; each source point retains either one map's argmax or exactly two map outputs (duplicates retained and counted). For each source-only interior point and candidate, opposing horizontal and vertical neighbors at fixed radii 2 and 4 tokens should have midpoints near the candidate. Enumerate both neighbors' candidates, require opposing displacement vectors to span area >1 token² to reject collapse/collinearity, score exp[-(horizontal midpoint error²+vertical midpoint error²)/2] in token units; take maximum compatible neighbor combination and average the two radii. Choose candidate of greatest support (tie first map); output exactly one candidate per source query. Compare single raw/blank/full contrast/matched contrast/random map, and equal two-map raw+blank, raw+contrast-full, raw+contrast-matched, raw+random. Actual distinct candidate counts differ and are disclosed. Two solver readouts: uniform MAGSAC and PROSAC ordered only by chosen support. Same 1444 blind source points, all target tokens, 8px, 5000 iterations, states 0/1/2, no ground truth before estimates frozen. Affine midpoint geometry is a diagnostic, not general novelty: [GMS CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Bian_GMS_Grid-based_Motion_CVPR_2017_paper.pdf) and [AdaLAM](https://arxiv.org/abs/2006.04250) establish local motion/affine outlier filtering as prior art; neither was reimplemented or run. Test verifies affine fixture, wrong center correction, collinearity and border guards. All earlier registration and ranking case records reproduced exactly.

## Actual result

Success8/16, each 15 trials per scene. Parenthesized number of all-seed success8 pairs.

| Arm | bark uniform | bark PROSAC | graf uniform | graf PROSAC |
|---|---:|---:|---:|---:|
| Raw | 0/1 (0) | 0/0 (0) | 6/9 (2) | 5/9 (1) |
| Blank full | 1/1 (0) | 0/0 (0) | 9/10 (3) | 8/10 (2) |
| Contrast full | 0/2 (0) | 0/2 (0) | 7/11 (2) | 5/11 (1) |
| Contrast matched | 0/3 (0) | 0/1 (0) | 8/11 (2) | 6/9 (2) |
| Random full | 0/3 (0) | 0/1 (0) | 5/9 (1) | 5/9 (1) |
| Raw+blank | 1/3 (0) | 1/2 (0) | 6/9 (2) | 6/11 (2) |
| Raw+contrast full | 0/2 (0) | 0/1 (0) | 7/10 (2) | 7/11 (2) |
| Raw+contrast matched | 0/2 (0) | 0/0 (0) | 5/9 (1) | 7/10 (2) |
| Raw+random | 0/2 (0) | 0/0 (0) | 6/9 (1) | 4/9 (1) |

Hard graf views: same 1444 proposals each arm, raw 334 /143 target-correct at 8px. Raw+blank selects 377/163 true (172/172 changed, 487/710 queries had two distinct candidates). Raw+contrast full 383/166 (215/238 changed, 363/506 had two distinct); raw+matched contrast 361/149; raw+random 348/144 (84/118 changed, 177/220 distinct). Thus some meaningful *candidate* signal beyond equal map count, but unmatched distinct count and true full contrast alone 369/171. Marginal recovery not stable actual registration. Grid and PROSAC P90 (0/1/2, px):

| Arm | graf5 uniform | graf5 PROSAC | graf6 uniform | graf6 PROSAC |
|---|---|---|---|---|
| Raw+blank | 27.97/52.29/20.42 | 9.49/46.57/48.64 | 47.42/29.12/46.37 | 17.53/36.85/15.70 |
| Raw+contrast full | 42.39/49.62/6.40 | 13.44/51.78/39.49 | 117.25/203.03/56.02 | 9.72/58.53/31.05 |
| Raw+contrast matched | 65.50/60.07/16.46 | 5.63/65.50/47.00 | 44.68/82.27/99.17 | 46.75/25.67/71.01 |
| Raw+random | 7.56/53.69/29.83 | 44.29/65.50/41.09 | 44.60/35.50/98.65 | 56.88/30.18/41.09 |

No stable rescue under three seeds of two SIFT-failed views; isolated good outcomes also occur under random union. SIFT all-seed success8 8 of 10 remains stronger. Local affine support can favor a coherent but incorrect region; no general reliability claim. Do not repeat with additional radii, strength, random solver seed or threshold to find a favorable result.

## Gate decision

Close geometric registration as a primary VisualDebias application with present controls: ordinary native baseline stronger, two hard view residuals not reproducibly solved with uniform fitting, standard confidence PROSAC or local candidate geometry. Holdout remains sealed. Retain diagnostic library and transparent negative results, not a Gold Seed-ready product.

One scientifically distinct remaining semantic audit is repeated-part ambiguity and pose change on the **locked development pairs**, using already defined semantic subgroups from [Telling Left from Right, CVPR 2024](https://telling-left-from-right.github.io/) (see [paper supplementary Table 6](https://telling-left-from-right.github.io/files/Telling_Left_from_Right_cr.pdf#page=13)). Establish if the standardized geo-aware subset exhibits a meaningful intervention-specific complementary effect beyond ordinary raw, fixed/reference and matched random. Groups/labels only for evaluation, not candidate restriction; if a restricted nearest labeled counterpart diagnostic is used, explicitly an oracle diagnostic. Existing literature already identifies semantic-part geometry and strategies; no novelty claim based on filter or group count. Do not open the independent split until a compelling candidate is frozen. If no systematic geometry-ambiguity residual or useful matched-control effect, consider stopping algorithm search under charter and prepare an honest comprehensive outcome instead of tuning.

29 unit tests passed, full repeated pipeline incl. all previous 33 arms and 18 new arms 39.73s. Local result SHA256 `755d21c7f4687b71862926805010c79a8f18e913d45eb4a74a3b74e957c85362`. No asset, third-party code, or records uploaded.
