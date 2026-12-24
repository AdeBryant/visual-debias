# Reliability pivot: fixed-prediction abstention vs fallback routing — 2026-12-25

## Purpose and protocol

Keep universal projection path closed. Test whether a spatial-intervention response adds information beyond ordinary confidence, separately from choosing a projection fallback. [Selective classification](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) and [PDC-Net](https://openaccess.thecvf.com/content/CVPR2021/papers/Truong_Learning_Accurate_Dense_Correspondences_and_When_To_Trust_Them_CVPR_2021_paper.pdf) establish abstention and confidence estimation as standard objectives; simple confidence fusion is **not a novelty claim**.

Fixed original raw and blank rank-20 full-projection predictions, 216 locked dev pairs, 1566 points, same grid retrieval. Reproduce 838 raw, 817 fixed hits; 103 fixes, 124 harms, 625 both wrong, 644 distinct output coordinates. Thus fixed fallback repairs only 14.15% of 728 raw misses, oracle ceiling +6.58pp; at fixed budget B theoretical repairs at most min(B,103). Independently transfer the same score definitions to **already selected** Oxford bark/graf 10 real pairs, 1280 points (2 scenes only), same original query sets and 16px criterion, reproduce each pair's raw/blank hits. Ground truth only labels outputs, not scores. No independent SPair holdout or official test. Neither claim that switching reduces encoder cost (both maps are computed) nor that abstention improves full-coverage accuracy.

Abstention: rank confidence for unchanged raw winner, exact accepted count at 50/75/90/100% (floor). Area under risk-coverage (AURC = mean prefix error rates, lower is better; stable tie order), accepted hits, risk, group coverage. Compare one-map max, top1–top2 margin, two-token-radius separated peak margin, reverse rank among **all** source tokens, equal-rank average of separated and reverse. Fixed-map anchor robustness: score of raw winner under fixed map minus best competitor **outside the same two-token disk around raw winner**, min with raw separated margin. Also coordinate displacement and equal-rank averages, fixed weights without label tuning. Group category folds alternate sorted categories, no training and no shared categories; not independent inferential replications. Ranking uses cohort score distributions; no calibrated deployment threshold claim.

Routing: 100% coverage, order how to replace raw output by fixed output at equal 10/25/50/100% attempted query counts. Random-by-pair order, low confidence, disagreement, fixed minus raw separated margin, reverse-rank advantage log(rank_raw)-log(rank_fixed). Retain regressions and unchanged outputs. Natural zero-cutoff switch (rank_fixed<rank_raw) separately: no fitted threshold; this was a descriptive post-run natural comparator. Extra stronger one-map average of max+separated margin+reverse ranks and +fixed anchor rank as post-run robustness check; reanalyze **same saved scores**, do not reselect predictions. All previous results reproduced.

## Selective risk result (fixed raw outputs)

| Score | SPair AURC | SPair risk50 / 75 / 90 (%) | Oxford AURC | Oxford risk50 / 75 / 90 (%) |
|---|---:|---:|---:|---:|
| Max | .3417 | 35.25 / 40.89 / 44.22 | .5597 | 63.75 / 69.48 / 71.88 |
| Ordinary margin | .3990 | 41.38 / 44.63 / 45.64 | .5686 | 61.41 / 67.92 / 70.14 |
| Separated margin | .3355 | 35.63 / 42.33 / 44.93 | .4768 | 52.66 / 64.69 / 69.36 |
| Reverse rank | .3778 | 37.55 / 42.33 / 44.14 | .5967 | 57.34 / 65.42 / 68.84 |
| Displacement | .3901 | 38.70 / 39.69 / 43.01 | .5680 | 47.50 / 62.08 / 68.40 |
| Anchor robust | .3137 | 32.82 / 40.20 / 43.72 | .4386 | 46.72 / 62.40 / 68.40 |
| One-map combo | .3286 | 33.33 / 39.10 / 43.51 | .4754 | 51.25 / 63.96 / 68.84 |
| Combo + displacement | .3213 | 32.31 / 39.44 / 43.36 | .4520 | 49.06 / 62.71 / 68.58 |
| Combo + anchor | .3089 | 32.57 / 39.27 / 43.58 | .4461 | 48.91 / 62.92 / 68.75 |
| Strong one-map | .31333 | 32.57 / 39.35 / 43.15 | .4871 | 55.00 / 64.58 / 69.18 |
| Strong + anchor | .29719 | 30.52 / 38.76 / 43.01 | .4578 | 50.31 / 63.33 / 68.92 |

SPair strong-plus-anchor AURC improves .01614, risk50 lower by 2.04pp (544/783 correct vs 528/783). Fold AURC even .32194→.30285, odd .30366→.29081; at 90% odd risk worsens .42857→.43143. Oxford strong-plus-anchor AURC improves .0293; bark .8677→.8538 and graf .2889→.2670. Oxford absolute bark risk50 remains 88.75%; pooled improvement cannot imply every scene is usable. SPair at 50% combined score coverage per category varies 16.88–71.83%, accepted-group macro risk35.29%; Oxford per-scene coverage28.28–71.72%, macro risk60.51%. This is **ranking evidence**, not generalizable uncertainty calibration. A second score map may simply provide extra information; need matched-rank and matched-energy random-map controls and within-pair fixed coverage, not label the effect uniquely positional.

## Routing result (100% coverage)

At 25% attempted budget SPair 391 attempts; Oxford 320. Net fixes minus harms:

| Priority | SPair net @10/25/50/100% | Oxford net @10/25/50/100% |
|---|---|---|
| Random pair order | -1 / -1 / -8 / -21 | +10 / +21 / +38 / +56 |
| Low ordinary margin | -7 / -5 / -10 / -21 | +7 / +11 / +29 / +56 |
| Low separated margin | -6 / -15 / -6 / -21 | +4 / +22 / +37 / +56 |
| Low reverse rank | +1 / 0 / -1 / -21 | +11 / +15 / +34 / +56 |
| Large displacement | +2 / -19 / -21 / -21 | +3 / +31 / +62 / +56 |
| Low one-map combo | -7 / +2 / -1 / -21 | +9 / +22 / +39 / +56 |
| Low combo+anchor | -4 / -2 / -12 / -21 | +9 / +27 / +42 / +56 |
| Fixed separated margin advantage | -2 / -5 / -8 / -21 | +14 / +23 / +43 / +56 |
| Fixed reverse advantage | +10 / +21 / +18 / -21 | +16 / +36 / +54 / +56 |
| Advantage combo | +9 / +11 / +24 / -21 | +23 / +34 / +42 / +56 |

With 25% budget reverse advantage SPair 53 fixes,32 harms,223 coordinates changed, +21/1566 (+1.34pp); both category-fold nets positive (+14,+7). Natural positive reverse advantage switch 464 attempts,244 changed,56 fixes,35 harms, 54.85% query micro vs raw53.51/fixed52.17 and pair49.07% vs raw47.12/fixed49.14. This is a simple known reverse-consistency criterion, not a new routing algorithm. Oxford same natural switch 474 attempts,316 changed,56 fixes,9 harms, accuracy32.11% vs raw28.44/fixed32.81; all-fixed remains stronger on Oxford hit rate. Crucially the anchor detects risk better but its inverse is weak fallback routing; do not equate high uncertainty with recoverability. For Oxford geometry random pair scores already positive because fixed projection improves both scenes; cost-matched net matters not standalone gain.

## Outcome / next gate

Positive but limited: controlled-map anchor confidence adds ranking evidence on two tasks; reverse advantage routing yields modest semantic net repairs across both category folds. Neither alone is novel or meets product quality. Follow next:
1. Freeze scores, compare extra **random20 and ~energy-matched random69** second-map anchors vs blank, plus same-rank partial blank/random; optionally contrast matched only on 108 disjoint development category pairs. Evaluate equal **within-pair** and pooled coverage, plus category sensitivity. Reject generic extra-map effect if blank does not improve beyond matched shams. All scores fixed, no threshold sweeps.
2. If positive, design mathematically grounded continuous-intervention stability certificate (score/distant-peak robustness for interpolation between raw and frozen projection; check near-boundary ties) and benchmark against one/two-map confidence and same compute view perturbations, exact risk coverage. This is about reliability and abstention, not unconditional PCK gains; explicit failure modes, compute costs, task-specific application. A two-map score that can only be made to look good on global coverage is not sufficient.
3. If robust, test one mechanism-specific repeated-part benchmark such as [SOCO §5.1](https://arxiv.org/html/2605.31597v4#S5.SS1) (candidate positions provided there for SOC-geo, distinct from blind retrieval; keep group split). Do not replace existing baselines with dual-DINO fusion already studied by [DuoDINO-SC, IEEE TIP](https://pubmed.ncbi.nlm.nih.gov/43185843/). No costly extra weights or benchmark unless evidence earns it.
4. Retain existing independent SPair holdout unopened. Do not use these positive early results as a completion claim.

19 unit tests pass. Actual GPU semantic program 14.33s; Oxford transfer 3.40s (not comparative latency). Local result hashes: semantic `fa8cb7457be7ba9e4ce3c74b13360da97bcd9480ec6e8ed0c0290fe22f22d06c`, reanalysis `c79497fc2c1d44de6a1f3395021900ac0de3256c656e7fb1876a49eea1ac6803`, Oxford `fec79fea37d6c48d7e9b3fb4c52b3f68df5c83a190cf88674dc5c41230972128`. Query records local only, no image/features/annotations committed.
