# Residual diagnostic, locked validation development set

Same 216 image pairs, 1566 annotated queries, 768 resolution, S/16 and rank 20, fixed blank SVD. Exact pair-mean top-1/top-5 reproduced from the baseline JSON before analyzing residuals. These are development-set diagnostics, not independent results, and no learned correction was fitted.

## Query-level outcomes

| Top-one decision | Queries |
|---|---:|
| Correct in both | 714 |
| Raw wrong, fixed correct | 103 |
| Raw correct, fixed wrong | 124 |
| Wrong in both | 625 |

Raw query-micro top-one 838/1566 (53.51%); fixed 817/1566 (52.17%). The earlier pair-mean improves from 47.12% to 49.14%; the micro average instead falls 1.34 points. Different pair/keypoint weighting explains these different aggregate directions.

| First correct candidate rank | Raw | Fixed |
|---|---:|---:|
| 1 | 838 | 817 |
| 2-5 | 210 | 263 |
| 6-20 | 225 | 245 |
| >20 | 293 | 241 |

| Candidate source | Queries containing a valid candidate | Query-micro rate |
|---|---:|---:|
| Raw top-5 | 1048 | 66.92% |
| Fixed top-5 | 1080 | 68.97% |
| Union of top-5 each (mean 6.56 candidates, max 10) | 1175 | 75.03% |
| Raw top-10 | 1150 | 73.44% |
| Fixed top-10 | 1211 | 77.33% |

Do not compare candidate union of two top-5 sets to a single top-5 set as if budget matched. Single fixed top-10 has higher coverage than union, so union gain alone does not establish useful complementarity. The unachievable label oracle of raw/fixed top-one choices covers 941/1566 (60.09%). Fixed reciprocal-rank fusion (RRF, constant 60, full-grid) yields 833/1566 top-one, 1082/1566 top-five; pair-mean 47.68% / 63.25%, below fixed 49.14% / 65.59%. This is a simple comparator, not a proposed algorithm.

Normalized source-target annotated displacement bins (scaled by target bounding box):

| displacement | N | Raw correct | Fixed correct |
|---|---:|---:|---:|
| <0.1 | 118 | 86 | 81 |
| 0.1-0.3 | 513 | 358 | 327 |
| >=0.3 | 935 | 394 | 409 |

Displacement groups differ in difficulty and are not a causal experiment.

## Known-content translation sanity test

18 source photographs, one per development category, each shifted exactly +/-64 pixels (four 16-pixel patches) on a 768 square black-padded canvas. Search only shared visible target region, exclude out-of-bounds and blank same-coordinate positions. Verified literal source/matched target patch RGB equality. Global context still changes. On 36 transformed image cases / 232 source-annotation queries, raw and fixed both retrieve all 232 exact target tokens, zero same-coordinate rank-one mistakes. Average true-feature similarity ~0.996 versus ~0.997; corresponding same-coordinate similarity ~0.701 versus ~0.693. This easy local-content-preserving test is saturated; it does not refute position bias under weak semantic content, other resolutions, occlusion or viewpoint change, nor prove geometry preservation.

## Prior art and next gate

- [INSID3 (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf) establishes projection-based debiasing and uses both original and corrected features for different tasks.
- [FoRIS (2026 preprint)](https://arxiv.org/abs/2609.03384) already uses adaptive positional correction; strength gating alone is insufficient novelty.
- [Preserve, Then Resolve (2026 preprint)](https://arxiv.org/abs/2604.23670) keeps multiple associations and resolves them through robust geometric estimation for relative pose; preserving Top-K alone is not a new idea.
- [Does Where Matter? (Dec 2026 preprint)](https://arxiv.org/abs/2612.31437) demonstrates distinct semantic/geometric trade-offs across architectures and tasks.
- [Bridging Viewpoint Gaps (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Qian_Bridging_Viewpoint_Gaps_Geometric_Reasoning_Boosts_Semantic_Correspondence_CVPR_2025_paper.pdf) adds geometry reasoning to semantic correspondence; generic geometry fusion is not a sufficient novelty claim.

Lock a truly image-disjoint next validation subset before fitting: official validation manifest pairs with both category-qualified image IDs absent from the 216-pair development subset. There are 244 pairs, 71 photos, 17 categories (no dogs; uneven category sizes). ID-only manifest generated, SHA-256 `6006e781db2e262c020102401b996e8efdda94b97729f6065350bac6cdf0999a`. No labels or features accessed for this held-out subset. Keep it unopened until candidate/rank and evaluation rules have been frozen. Report both pair-mean and query-micro, equal candidate budget, category limitations, and independent geometry checks; preserve official test untouched.

Next: compare fixed and adaptive correction and candidate-budget-matched reciprocal/local relational consistency, using development only for mechanism design. No new algorithm claim until isolated gains over competitive controls appear on the locked image-disjoint subset and useful geometry is retained. If gains are only from more candidates or already-established ranking/geometry techniques, pivot rather than overclaim. 


## Follow-up: exact per-query shortlist budget and standard no-training selectors

On precisely the same 1566 development queries, the 5+5 union contains 5, 6, 7, 8, 9, or 10 candidates on 396, 536, 284, 158, 88, and 104 queries respectively. For every query, set m to that query's exact deduplicated union size; compare raw top-m and fixed top-m:

| Candidate source | Covered queries | Query micro | Pair mean |
|---|---:|---:|---:|
| Raw top-m | 1099 | 70.18% | 62.59% |
| Fixed top-m | 1144 | 73.05% | 69.84% |
| Deduplicated union | 1175 | 75.03% | 71.21% |

Versus fixed top-m, union-only hits =54, fixed-only=23, both=1121. Net +31/1566 = +1.98 points, not merely candidate count, but only a modest oracle coverage advantage; actual top-one remains to be improved. Compared to raw top-m, union-only=98, raw-only=22, both=1077.

Fixed 50:50 average of normalized cosine-score maps, no fitted parameters: pair mean top-one 47.57%, top-five 61.93%, query micro top-one 834/1566. The baseline fixed projection (49.14% pair mean) remains stronger on the original primary metric than fixed score fusion or RRF.

A fixed, label-free reverse-rank baseline evaluates each candidate's rank of its source query against **all source patch candidates**, takes the better of raw/fixed reverse ranks, and breaks ties by RRF60 forward score then token index. Use exactly the same m for each of three candidate pools, and use the same reranker for all. Results:

| Pool + fixed reverse-rank selector | Top-one point count | Pair-mean top-one |
|---|---:|---:|
| Raw top-m | 850 | 47.52% |
| Fixed top-m | 846 | 48.75% |
| Union | 853 | 48.55% |

A small micro advantage over raw rank-one (853 vs 838) is offset by failure to exceed the fixed projection's original pair-mean 49.14%. This is a useful negative control, not a new method. No further tuning of this selector on repeatedly viewed data is justified without a distinct empirically supported hypothesis. Timing not controlled across arms here; no speed claims. Neither held-out split nor official test was touched.

The nearest precedent for combining raw and projected features is INSID3 itself (sections 3.2–3.4, different task: raw same-image structure, projected cross-image correspondence, backward filtering and score combination). [SCOT (CVPR 2020)](https://openaccess.thecvf.com/content_CVPR_2020/papers/Liu_Semantic_Correspondence_as_an_Optimal_Transport_Problem_CVPR_2020_paper.pdf) spatial consistency is also established; [A Tale of Two Features (NeurIPS 2023)](https://papers.neurips.cc/paper_files/paper/2023/file/8e9bdc23f169a05ea9b72ccef4574551-Paper-Conference.pdf) simple normalized-feature fusion is an expected baseline. Don't claim generic two-arm geometry fusion as novelty.

Expanded diagnostic aggregates SHA-256 `2849ee673fd9024dd79d304f5f7e049854004a2b6ee6043bee369807112779ca`. Code in scripts/diagnose_spair.py is the completed expanded diagnostic; all prior aggregate assertions passed.
