# Controlled spatial probe and stronger reference controls (2026-12-25)

Both runs use only the existing 216-pair development cohort and frozen ViT-S/16 checkpoint, no tuning or learning, no holdout/test access. Code and protocols are recorded to enable exact follow-up. No new algorithm or empirical generalization claim.

## 1. Translation experiment: difficult patch sampling vs absolute-coordinate traps

First already-used source photo in each of 18 development categories. 768 square, patch stride16. 32 dense patch centers sampled in lowest and highest quartiles of mean absolute grayscale gradient per source image (seed 20261225, disjoint strata, common interior), mean gradients 4.60 vs 23.66. Texture is only a local pixel-variation proxy, not semantic weakness.

Target formed by exact integer-pixel horizontal translation +/-64,65,68,72,80 pixels on a same-sized zero-padded canvas. Search only patches fully inside visible content; query subset fixed across all offsets and both arms. For whole-patch offsets verify every corresponding RGB patch is literally equal. For shifts with a fractional patch component, the nearest target cell is not necessarily the same sampled RGB patch. Threshold tolerance 8 pixels in resized image; mean nearest-grid error as oracle 0,1,4,8,0 px respectively. At half-stride two horizontal candidates meet tolerance. 1152 queries per stratum per offset, dependent repeated points/images, not independent observations.

| Offset px (phase mod16) | Low-texture raw top1 | Low fixed | High raw | High fixed |
|---|---:|---:|---:|---:|
| 64 (0) | 86.55% | 90.28% | 96.35% | 98.26% |
| 65 (1) | 80.90% | 84.55% | 93.49% | 95.66% |
| 68 (4) | 67.71% | 68.14% | 71.35% | 71.79% |
| 72 (8) | 73.96% | 75.26% | 67.88% | 66.67% |
| 80 (0) | 81.86% | 85.59% | 94.79% | 97.57% |
| Mean of offsets | 78.19% | 80.76% | 84.77% | 85.99% |

At 68px, low-texture mean location error raw 10.18 -> fixed 11.65 px; high 9.21 -> 11.02px. At 72px both also worsen (low 13.39 -> 14.25, high 13.81 ->16.13). Whole-patch cases improve. Over all 11,520 queries/conditions, wrong rank-one at the original same coordinate raw 1, fixed 2. Do not attribute the large subpatch-phase accuracy change to absolute-coordinate shortcuts. These conditions include changes to patch sampling and global context, not pure position intervention; larger/smaller offset also changes retained content.

Descriptive cross-photo control: cyclic different-category pairing among the 18 development source photos, compare same-coordinate cosine to mean of four ±4-token horizontal/vertical neighbors. No correspondence truth; different categories do not certify all same-location scores wrong. Average coordinate excess low texture raw +0.00233 -> fixed -0.00094 (506 points); high raw +0.00120 -> fixed +0.00012 (546). Reduced small same-coordinate preference does not establish the cause of semantic matching failure.

Conclusion: high-information new evidence that sampling phase and texture matter, and low texture benefits somewhat more from fixed projection under easy aligned shifts. Most errors are not strict same-coordinate traps by the declared definition. Avoid making stronger projection the sole response.

Relevant prior work: [SeeFine, Nov 2026](https://arxiv.org/abs/2611.41047) directly studies frozen ViT dense shifted patch execution; a phase robustness observation is not itself novelty. [INSID3](https://openaccess.thecvf.com/content/CVPR2026/papers/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf#page=4) already studies coordinate-aligned affinity in low-content regions.

Controlled probe local aggregate SHA256 `35b1bb5524f1a825f5f9ed95ef9b57b543790259b4a9c35d5ac62e8f43ceb4bb`.

## 2. Stronger matching / adaptive baselines

The [INSID3 public keypoint implementation](https://github.com/visinf/INSID3/blob/main/models/insid3.py) calls Gaussian-weighted soft-argmax (sigma 7 token units, softmax temperature .04); [keypoint helper](https://github.com/visinf/INSID3/blob/main/utils/keypoints.py) applies Gaussian weighting to logits before softmax. Independently implement this mathematical decoder using existing square resize, nearest source query, pixel-center target coordinates and fp32 features. Official source uses different coordinate scaling and mixed precision; this is **an aligned internal baseline**, not official PCK replication. Our reference black SVD matches the code's centered normalized-black basis concept, even though paper describes noise.

[FoRIS §3.1 Eq.2–3](https://arxiv.org/html/2609.03384v1) uses cosine between normalized mean foreground reference prototype and mean normalized target descriptor with hard gate theta=.80, applying fixed projection only when alignment below theta. Mask-conditioned segmentation system not reproduced. Two transparent keypoint adaptations: source query descriptor, or a mean of supplied source query descriptors (no target labels). Compare both same-budget scores and Gaussian decoder. No threshold tuning.

| Arm | Grid pair mean | Grid query micro | Gaussian pair mean | Gaussian query micro |
|---|---:|---:|---:|---:|
| Raw | 47.12% | 53.51% | 47.37% | 54.02% |
| Fixed | 49.14% | 52.17% | 48.82% | 51.98% |
| Per-query semantic gate | 49.14% | 52.17% | 48.82% | 51.98% |
| Per-pair prototype gate | 49.21% | 52.23% | 48.89% | 52.04% |

Per-query alignment range 0.269–0.772, so all 1566 queries debiased. Per-pair range 0.372–0.813, 213/216 pairs debiased. Thus this transfer of fixed .80 gate mostly collapses to fixed, not a competitive improvement, but does not establish failure of full FoRIS or the published SPair protocol. Gaussian decoder slightly reduces localization error (raw 83.14 ->82.26; fixed 68.57 ->67.76) without overturning conclusions. Baseline grid pair means reproduce exactly. No claim that we beat official published numbers.

Reference control local aggregate SHA256 `ca1373c4887c222d679be4c7e2e39b633c9fd6f563a84a1b8fedf7ea80490f04`.

## 3. Next narrow gate (not yet run)

Disambiguate projection improvement from post-projection normalization rather than merely fitting another gate. With unit raw features q,t and basis U, raw similarity is q_perp dot t_perp + q_parallel dot t_parallel; fixed debias similarity is q_perp dot t_perp divided by residual norms. Evaluate same locked development points: raw, removal without re-normalization (unnormalized residual score), norm-only diagnostic (not a cosine score), standard full projected cosine, and projected subspace energy/score decomposition on raw-vs-fixed decision flips. Compare correction-vs-harm, whether changes come from removed component or denominator, and score gap on true candidates/rank-one decoys (truth only for diagnosis). Do not use target labels to choose query candidates during inference. If effects are mostly normalization or sampling and not stable identifiable coordinate bias, test a robust, explicitly task-aware reliability/geometry-preserving correction rather than unconditional subspace removal. Only freeze a candidate after strong controls, then use untouched image-disjoint holdout. No new method claim from this wake.
