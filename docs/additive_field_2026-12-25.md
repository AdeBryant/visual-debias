# Additive position fields inspired by BFD and DVT — 2026-12-25

## Literature and mechanism

- [BFD, 2026](https://arxiv.org/abs/2601.05328) uses layer/position/content factorization. [Does Where Matter? §10.2 and Table 7](https://arxiv.org/html/2612.31437v1#S10.SS2) compares subtracting a per-position mean and subtracting the centered position factor. Their BFD calibration uses 5,000 COCO images; our nine-photo variant is an intentionally small, clearly labeled approximation.
- [Denoising Vision Transformers, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf) and [released per-image implementation](https://github.com/Jiawei-Yang/Denoising-ViT/blob/main/main_img_denoising.py) optimize image-specific neural semantics, shared artifact and residual fields using many augmented views, then train a denoiser. This motivates matching the same content at different grid positions. We do **not** copy their code or claim a full DVT reproduction; our experimental simplification estimates one universal additive 2D field from few frozen calibration images, no neural field or denoiser fitting.
- Given unit feature z_i(p) at position p, model z_i(p) ≈ c_i+b(p). Compare exactly pixel-aligned source p and shifted target q from the same image. Solve min sum ||b(q)-b(p)-(z_shifted(q)-z_native(p))||² across fixed translated views, graph incidence B, connected graph and zero-mean gauge. Solve sparse normal equations with one pinned position, then subtract field (preserves feature channels, unlike projection). Exact synthetic recovery and disconnected/collapse guards tested. Context/padding still change, so fitted differences are not a pure causal positional mechanism.
- [FlexGlue](https://github.com/cvg/flexglue) uses jointly refined dense feature maps and subpixel refinement; trained system, not a directly comparable frozen one-forward baseline. [Telling Left from Right](https://github.com/Junyi42/GeoAware-SC) uses landmark relabeling in its full adaptive prediction path; no copying that side information. Same-extra-forward coordinate-only flip alignment is a fair baseline, not claimed to reproduce their result.

## Frozen comparison

Nine original calibration categories/photos, eight whole-token translations (±1 and ±4 horizontally/vertically), zero padding. Exact matching shifted blocks asserted; all valid geometric overlap edges. Native BFD full and centered BFD-pos, same augmented encoder views' valid-position mean centered (BFD-aug-pos), centered blank coordinate field, graph-equation field, its spatially permuted equal RMS control, BFD/aug/blank position fields rescaled to graph's RMS displacement (not equivalent post-normalization norm removal). No holdout. 108 disjoint development category pairs, 778 queries, raw 422/778 and blank projection 399/778 reproduced. Geo-aware groups as before, annotation only after score. Nine separate photos' ±2-token shifts never used for calibration, compare same content and wrong counterpart orthogonal offset four tokens; same source overlap masks for all. Rotation/affine/perspective (27 cases, 3456 points, prior evaluation queries fixed) compare target lattice coordinates. Calibration encodes 9×9 images; downstream graph uses one precomputed field, no added forwards at inference. Empirical field RMS .2902, calibration difference relative LS residual .6550 (large residual; additive model not exact).

| Arm | Semantic hits /778 | Pair macro | Geo hits /443 | ±2 aligned drift | Geometry mean px | Hit16 |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 422 | 47.85% | 201 | .007849 | 14.78 |70.31%|
| Blank projection |399|49.91%|170|.007305|17.44|70.25%|
| BFD-full |398|47.40%|177|.027122|17.98|62.73%|
| BFD-pos |386|46.22%|171|.019289|18.04|62.85%|
| BFD-aug-pos |400|48.60%|182|.011982|16.08|69.39%|
| Blank coordinate field |376|43.57%|168|.011656|19.67|69.04%|
| Graph field |408|46.49%|193|**.005893**|14.68|70.89%|
| Graph spatial shuffle |363|40.95%|175|.082852|26.65|35.10%|
| Matched-RMS BFD-pos |403|49.07%|178|.013552|16.04|68.32%|
| Matched-RMS BFD-aug |406|49.20%|182|.010211|15.86|70.23%|
| Matched-RMS blank-pos |420|51.47%|186|.009624|16.06|70.49%|

Graph reduces matched-content feature drift **24.9%** on unseen displacement sizes and calibration-disjoint photos, while wrong-match drift .17574→.17653 (not collapsing wrong features). All matched-RMS alternative fields increase drift; shuffled field dramatically harms. Geometry marginally improves pooled mean and hit16, macro case P90 excess25.83→25.38. Graph semantic fixes19, harms33 (net−14; category deletion net always −15..−10), pair mean declines. Stronger matched blank coordinate field micro−2 but gains pair macro, harms geo by15 and worse geometric mean/shift. Thus base graph genuinely targets **a limited displacement-sensitivity axis**, but does NOT pass joint semantic utility. Do not tune field amplitude after seeing this result.

## Next evidence gate

User asked further reference-project inspiration. Two distinct high-value follow-ups are justified by literature and existing evidence: (1) fixed aligned multi-view feature average (explicit prior-art baseline, no training) vs unaligned equal cost and graph-before-alignment, testing whether direct view invariance transfers better to semantics; (2) model-scale transfer. [Does Where Matter? Table 12](https://arxiv.org/html/2612.31437v1#S13.SS2) reports DINOv3-S small keypoint gains (+0.3 BFD, +0.6 INSID3) compared with its B backbone (+5.1, +5.7), on their own protocol. Small-only negatives do not justify declaring architecture-wide failure. A verified B weight from the user's pre-existing source family (~343MB, Meta license) is worth one same-protocol comparison if available without substantial work or user interruption. Freeze evaluation set and controls, compare on same backbone, not only small-vs-base headline. Direct flip as a same-extra-forward comparator is also warranted because the prior gate computed flip features and discarded them. No assumption any of these will establish novelty or success. No independent semantic holdout until robust candidate.

34 unit tests pass; actual full run 44.42s, includes fitting, encoder, all tasks and controls. Local result SHA256 `521219af0988c4511476150a07549e43fc4595bf53c34e9c34eeb700392a17d5`. No source weights/data/feature fields uploaded.
