# Stage A: falsifiable baseline, before proposing a new algorithm

## Question and prior art

Absolute position may be a nuisance in cross-image semantic correspondence but indispensable for other tasks. The candidate hypothesis is an offline, rank-matched correction fitted from content-preserving displaced views, evaluated once per image. It is not enough to show that known warps help or that fixed debiasing can be tuned.

- [INSID3, CVPR 2026 Oral](https://visinf.github.io/INSID3/): training-free positional subspace projection. Its [supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cuttano_INSID3_Training-Free_In-Context_CVPR_2026_supplemental.pdf) Table 5 already uses aligned transformed-view averages. Equal-dimensional compression is also discussed.
- [DVT, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf): transformed-view position/feature separation and learned denoising.
- [FoRIS, preprint](https://arxiv.org/abs/2609.03384): adaptive debiasing; adaptive strength alone is not novel.
- [SeeFine, preprint](https://arxiv.org/abs/2611.41047): denser patch sampling can improve shifted-view consistency without a projection.
- [Geometry-Aligned Semantic Matching, preprint](https://arxiv.org/abs/2610.03167): homography augmentation counters token-position shortcuts during DINOv3 adaptation.
- [Preserve, Then Resolve, preprint](https://arxiv.org/abs/2604.23670): rank-one errors may retain valid candidates in a small set.
- [Does Where Matter?, preprint](https://arxiv.org/abs/2612.31437): removing position can damage geometric tasks. Semantic correspondence alone cannot establish geometry retention.

## A0: implementation and controls

Use one frozen checkpoint/layer, square size 768, initial rank 20 (not an optimum), same preprocessing, matcher and precision across arms. Independently verify the reference implementation against [INSID3 source](https://github.com/visinf/INSID3); its current code uses normalized black for the basis. For S/16, C=384 and the shared CLI default of 500 is invalid (full-space collapse); assert requested rank, actual rank, numerical rank and pre-normalization residual norms. Never silently clamp rank. Keep actual metrics separate from source-reported Base/768/rank 20 results.

The official INSID3 CLI defaults to SPair test. For faithful reproduction during development, explicitly set args.split="val" in a local wrapper and assert it, log pair IDs. Use the same frozen baseline in both arms. This repo's optional first diagnostic instead uses a discrete token-grid matcher for cheaper residual analysis; don't compare it numerically to published soft-argmax PCK.

## A1: locked diagnostic

Use the official SPair validation split, 12 pairs/category selected by predeclared seed and hash ordering; 18 categories expected. Inspect actual manifest and verify files. Fit any learned candidate exclusively on authorized training imagery, with image-level separation verified; don't tune on official test. Cache by category-qualified image ID + exact preprocess/checkpoint/layer. Report pair-mean PCK-style top-1 and top-5 token-grid hit, per-category scores, and grid oracle. Record coordinate-trap frequency only when the GT position is outside the source-coordinate neighborhood, and distinguish the denominator from pair-mean PCK. Report paired changes, not independent point-level intervals for correlated images.

For displacement tests hold canvas fixed, compare 0, 16-pixel and 4-pixel shifts separately, align common interior and mask boundary; assert aligned raw patches for the whole-patch condition. Whole-patch motion still changes global/boundary context, so it is not pure coordinate causation. Use content-only and mismatched patch controls. If only subpatch effects improve, explore sampling not positional projection. Evaluate independent planar geometry on held-out [HPatches full sequences](https://github.com/hpatches/hpatches-dataset), using provided homographies, split by sequence and report illumination/viewpoint separately. This is not depth or 3D orientation.

## A2: proceed/stop decision (provisional)

Only proceed to a candidate if residual coordinate-related errors remain after raw and matched-rank fixed references, with enough eligible queries to interpret the error rate. Examine whether top-five recovery is already high, in which case reranking may be a better explanation. Compare candidate against fixed INSID3 and relevant adaptive prior work on same pairs, rank, precision and one-pass cost. Multi-view averaging may serve as a higher-cost reference, not a weak sole comparator.

Stop or pivot if the apparent improvement is only synthetic, depends on a collapsed/undertuned reference, disappears when sampling is controlled, or hurts independent geometry. Do not claim a new method or general benefit until evidence exists. Frozen official test is for final evaluation only after predeclared selection.

## Release gate

2026 seed call required an OSI-licensed public project. Keep original numerical core independent of third-party weights; DINOv3 carries [its own custom license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), standard DINOv2 is Apache-2.0 and a weak-position-bias control. Do not bundle third-party model/data/code, feature dumps or fitted matrices without terms review; eventual license and next edition eligibility are separate decisions. No paid GPU resource authorized by this protocol.
