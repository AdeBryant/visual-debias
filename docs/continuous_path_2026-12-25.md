# Continuous attenuation-path stability audit — 2026-12-25

## Algebra and scope

For unit query q, unit candidate x_j, and orthonormal U, use common strength s in [0,1] for q and x_j under I-sUU^T. Set t=2s-s², a=q^T x_j, b=(U^Tq)^T(U^Tx_j), e=||U^Tx_j||². After removing the common positive query norm from the ranking, f_j(t)=(a-tb)/sqrt(1-te). Its derivative has numerator -b+ea/2+ebt/2; there is at most one stationary point t*=(2b-ea)/(eb) when eb != 0. Evaluate interval endpoints and any interior critical point. Over each of eight fixed equal t-intervals, the raw winner's lower bound minus the maximum competitor upper bound is a sufficient positive margin; take the minimum across intervals. No winner outside a fixed two-token disk is possible if the basin margin is strictly positive (inside-basin changes allowed). Exact-token margin excludes only the raw winner. Ties or small/negative bounds unresolved, not evidence of a flip. Residual norm checks and a numerical gap 1e-10 guard float64 operations, not formal outward-rounded floating-point verification. No certification of correctness, Gaussian decoder, arbitrary perturbations or data outside this fixed projection path.

A synthetic normalized four-channel case in tests has positive endpoint score differences ~.0102, .0208 but negative interior difference ~-.0063. Includes near tie and collapse guards, dense direct normalized-cosine sanity (1001 t values; sanity only, not proof). [Certified Cosine](https://arxiv.org/abs/1910.02478) and [RetrievalGuard](https://proceedings.mlr.press/v162/wu22o.html) address different retrieval verification settings: no general certification novelty claim. [Probing the 3D Awareness of Visual Foundation Models](https://openaccess.thecvf.com/content/CVPR2024/papers/Banani_Probing_the_3D_Awareness_of_Visual_Foundation_Models_CVPR_2024_paper.pdf) distinguishes semantics and geometric consistency; the tasks here are separate.

## Frozen development protocol

Reuse exactly the locked 216 SPair pairs, 1566 points and 10 Oxford pairs, 1280 points; raw same outputs and blank endpoints exactly reproduced. Original rank20 blank, nested original-seed random20 and random69 paths (match blank rank / approximate mean energy respectively), no candidate tuning. All comparisons share the same cached encoder features. Eight equal t subintervals, nine sampled endpoints. Record exact and basin agreement between raw/full endpoint, observed departure from raw token/basin on sampled path, interval-certified counts, risk at certificate count for raw strong one-map, raw separated margin, original blank combo, endpoint margin, sampled margin, and all three envelope margins. Equal-coverage pooled and within-pair comparisons use the previous fixed four-score rank average with the path bound as fourth signal; path margin used for comparisons omits common positive query norm, which preserves within-query candidate orders but is a different cross-query confidence scale. No changes to raw predictions. No held-out split.

## Actual stability versus correctness

| Cohort/arm | Exact certified / endpoint agreement | Basin certified / endpoint agreement | Basin endpoint agree but sampled escape |
|---|---:|---:|---:|
| SPair blank | 546 / 922 | 882 / 1125 | 2 |
| SPair random20 | 909 / 1354 | 1307 / 1469 | 0 |
| SPair random69 | 362 / 1181 | 875 / 1375 | 0 |
| Oxford blank | 195 / 570 | 420 / 680 | 4 |
| Oxford random20 | 618 / 1118 | 944 / 1198 | 0 |
| Oxford random69 | 106 / 995 | 438 / 1117 | 1 |

No observed exact-token interior flip with endpoints agreeing in either real cohort at these nine samples, unlike synthetic fixture; does not establish absence between samples. Actual basin departures with endpoints agreeing are rare but nonzero (2/1125 and 4/680 for blank path). Many endpoint-agree cases unresolved by the sufficient bound (SPair 243 basin, Oxford 260); unresolved cannot be interpreted as unstable. Blank basin certification covers 56.32% SPair, 32.81% Oxford; those points still have substantial correctness error. More conservative random69 bounds despite similar mean removed energy demonstrate coverage is not an inherent confidence comparison.

Matched accepted count risk (%; lower better):

| Cohort / bound | N | Certified risk | Strong raw | Sep | Blank endpoint combo | Own endpoint margin | Random20 bound | Random69 bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SPair exact | 546 | 34.62 | 26.56 | 30.22 | 25.46 | 36.08 | 38.10 | 39.93 |
| SPair basin | 882 | 35.49 | 34.58 | 37.64 | 31.97 | 35.37 | 37.19 | 37.19 |
| Oxford exact | 195 | 29.23 | 25.64 | 23.59 | 20.00 | 24.10 | 41.54 | 54.87 |
| Oxford basin | 420 | 33.81 | 43.10 | 38.33 | 38.57 | 33.10 | 40.71 | 45.00 |

Sampled margin equals endpoint margin risk at these counts. Oxford basin both scenes beat random paths at their own certification counts, but pooled envelope does not beat own endpoint margin; graf 30.25% vs 28.61% endpoint and bark 58.49% vs 60.38% endpoint. Bark absolute error poor. SPair cert risk is worse than strong/blank combo. Hence no correctness-based certificate claim.

| Rank confidence | SPair AURC / within-pair risk50 | Oxford AURC / within-pair risk50 |
|---|---:|---:|
| Original blank anchor combo | .29719 / 38.57% | .45779 / 61.56% |
| Basin endpoint gap combo | .29721 / 38.57% | .45891 / 61.88% |
| Basin envelope gap combo | .29685 / 38.02% | .45675 / 61.56% |
| Random20 basin envelope combo | .31196 / 38.70% | .47170 / 62.19% |
| Random69 basin envelope combo | .31070 / 39.24% | .47623 / 62.34% |

SPair envelope relative to original anchor only improves 4 accepted hits at same within-pair count; alternating even fold 41.44→41.71 and odd 35.62→34.25%. Oxford no improvement in within-pair combo; min-robust envelope 59.06 vs endpoint anchor 59.38%, with higher pooled AURC (.44353 vs .43857). No reliable practical incremental ranking gain over endpoints. Preserve exact mathematical scope and counterexample as a useful optional diagnostic, not a flagship algorithm or reason to open the holdout.

## Decision

Close confidence-ranking-by-continuous-path as a primary candidate. More intervals or threshold tuning cannot remedy absence of competitive application evidence. Universal feature deletion remains closed. A meaningful remaining branch is to evaluate the **actual geometric registration task**, not just pixel-hit confidence: with no ground truth in source point selection or candidate selection, compare fixed raw/blank/contrast matching under identical robust homography fitting (including conventional SIFT and same-budget candidate consistency). Score independent grid transfer and failures with the two available Oxford scenes first; only if an application-level residual with measurable complementary benefit is observed, expand to additional author-hosted scenes or another distinct task. Raw/blank path diagnostics are supporting optional evidence; do not turn simple scientific probe into a false completion claim. No sealed semantic holdout.

23 unit tests passed. Run v1 22.66s, v2 22.80s (full pipeline includes encoder and random sham maps; not isolated overhead). Exact pooled/within metrics reproduced in v2 with extra accepted-count comparison. Local v1 SHA-256 `c4a5cec6d0d9479fc5d2ca62794bc81e79b20a97eadbb2665f81db3ae1622784`; v2 `d982af9758e54873b99c04055db8e2d03c9f42afc5c855e0b93a505bd6dd04c6`. No image, weights or record upload.
