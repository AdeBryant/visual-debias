# Matched second-map shams and equal within-pair coverage — 2026-12-25

## Frozen protocol

Compare the unchanged raw prediction (216 SPair development pairs, 1566 queries; 10 Oxford pairs, 1280 queries) under the already fixed strong one-map rank average (max, separated margin, reverse rank) and equal-weight fourth anchor score. Also min(raw separated margin, second-map anchor). Same predictions, labels, raw signals and blank anchor reproduced query by query against the prior result (tolerance 1e-8). No target labels in prediction/score creation; no independent holdout or official test.

Second maps: blank full rank 20, partial blank strength 0.1724838626 (prior unlabeled energy match), nested Gaussian QR rank 20 and 69 for three predeclared seeds 20261225–20261227, with first seed identical to previous controls. SPair mean token energy removed: blank full 18.0358%, partial 5.6852%; random20 5.6852/4.9263/5.5550%, random69 17.8578/17.4665/16.7875%. Oxford 18.3072%, 5.7707%; random20 5.3485/3.6118/5.6196%, random69 18.5128/15.2601/17.2689%. Energy means over unique images (250 SPair, 12 Oxford) and equal-sized grids; no per-token energy matching. Compute scores directly from normalized raw dot products and low-rank factors, no second encoder forward.

Pooled ranks normalized within cohort and compared at identical accepted counts. **Within-pair**: normalize score ranks separately within each image pair (no other pair changes its scores), accept floor(coverage * pair points) with at least one, stable tie order, report micro risk and pair-macro risk over every pair. SPair nominal 50% means 739/1566=47.19%; Oxford 640/1280=50%. No threshold optimization.

## Main results

Lower risk/AURC is better. Ranges show all three fixed seeds; no best seed selected.

| Score | SPair pooled AURC | SPair within-pair risk50 micro / macro % | Oxford pooled AURC | Oxford within-pair risk50 % |
|---|---:|---:|---:|---:|
| Strong one-map | .31333 | 38.97 / 46.01 | .48709 | 63.75 |
| Sep only | .33549 | 39.92 / 47.21 | .47683 | 62.19 |
| Blank full + strong | .29719 | 38.57 / 45.58 | .45779 | 61.56 |
| Blank full min robust | .31366 | 39.92 / 46.08 | .43857 | 59.38 |
| Blank partial + strong | .31148 | 38.97 / 45.73 | .46731 | 62.19 |
| Random20 + strong | .31103–.31244 | 38.70–39.11 / 45.61–46.70 | .47108–.47208 | 62.03–62.50 |
| Random69 + strong | .30969–.31081 | 38.29–38.84 / 45.55–45.85 | .46970–.47240 | 62.19–62.81 |
| Random20 min robust | .33134–.33433 | 38.84–39.78 / 46.30–47.82 | .47520–.47758 | 61.41–62.81 |
| Random69 min robust | .32765–.33310 | 39.24–40.32 / 46.90–48.37 | .47233–.48093 | 61.72–62.97 |

SPair pooled full blank > all six shams in both alternating category folds; at within-pair 50% full blank repairs only 3 accepted hits over strong (285 errors vs 288 out of 739). One rank69 sham has fewer errors (283); even/odd folds similarly do not dominate shams. At nominal 75/90% full blank micro risk 41.45/42.98, strong 41.63/42.98; on some counts partial or random controls are better. The partial blank **does not reliably beat the original same-rank, exact-mean-energy random20** on SPair. Thus global confidence separation is real in this sample but not a dependable local semantic ranking advantage.

Oxford full blank min has risk50 59.38% against separated-only 62.19%, strong 63.75%, random min 61.41–62.97%; at 75/90% 65.21/68.87% vs separated 66.56/69.91%. Both scenes benefit at equal pair counts (bark 89.38%, graf 29.38% at 50%), but bark remains unusably high risk, only two scenes. Partial blank and random control ranges overlap. The full blank's advantage could reflect scene-level confidence rather than uniquely a causal position mechanism; no broad or formal significance claim.

## Gate decision

**Mixed evidence.** Full blank adds pooled information beyond generic second-map shams, and the fixed two-scene geometry branch retains some within-pair value. The local semantic criterion fails a robust matched comparison. Keep universal projection closed; do not nominate this simple confidence score as a standalone product or unlock the independent set. One bounded development-only continuous-strength audit is justified to test the narrower, distinct value of a mathematically interpretable stability guarantee for a user-chosen projection range (not another confidence weight sweep). Compare endpoint agreement and same-energy random path, exact-vs-two-token basin, conservative unresolved cases and fixed coverage. If it provides negligible additional knowledge or risk value, close this proposed mechanism, retain diagnostic evidence and reconsider the reusable core.

20 unit tests passed; actual run 17.52s (all shams, cached features, not isolated comparative timing). Local result SHA-256 `32b13e79a468882da241f88f447f17938140ece0805eca82f2cce21bc78a53a8`. No raw assets/query records committed.
