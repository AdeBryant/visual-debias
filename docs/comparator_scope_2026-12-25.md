# Comparison scope: DVT, FeatSharp and a fixed-effects control

Checked original papers and official implementations on 2026-12-25.
This is a technical planning note, not claiming measured superiority.

- [Denoising Vision Transformers, ECCV 2024, §4.2](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf) separates semantic, position artifact and residual terms jointly using transformed views and neural fields; subsequent training gives a reusable denoising network. The [official repository](https://github.com/Jiawei-Yang/Denoising-ViT) lists DINOv2, DeiT, CLIP and others, not DINOv3 in the reviewed checkpoint table. Its documented stage-one dataset uses 10,000 VOC examples and has a compiled tiny-cuda-nn dependency. It is directly relevant prior art, not a baseline one can dismiss because trained. A fair comparison on its actual supported shared DINOv2 checkpoint would use the same frozen encoder, pixel crops, patch grid, full search candidates, valid masks, and scene split, while reporting the prior denoiser's extra training budget and inference cost. Do not port its checkpoint across backbone/dimensions or compare to its segmentation numbers on different datasets. MIT-licensed source permits reuse subject to notices; no DVT code was reused here.
- [FeatSharp, ICML 2025](https://proceedings.mlr.press/v267/ranzinger25a.html) solves learned high-resolution feature upsampling, including tiled views. Its [official repository](https://github.com/NVlabs/FeatSharp) provides a trained upsampler API and an example 9,000-step training run; it is licensed NVIDIA Source Code License-NC, separately from our Apache-2.0 source. Do not bundle or incorporate its code. An apples-to-apples experiment needs a separately permitted checkpoint, a common backbone/resolution/output grid and a common dense task with equal inference accounting. It cannot be fairly ranked alongside cached-tile exact patch retrieval from the published results. Our known-origin segmentation diagnostic did not earn an expensive upsampling comparison yet.

## A more stringent analytic baseline

Overlap subtraction is a small linear specialization of separating position and content, not a first invention of the decomposition. For global physical patch g observed at local positions p_i (i = 1,…,m_g), consider the unweighted fixed-effects objective

```
min_{b,mu} sum_g sum_i ||z_gi - mu_g - b(p_i)||².
```

Eliminating each per-patch content mean yields

```
min_b sum_g (1 / m_g) sum_{i<j} ||(z_gj - z_gi) - (b(p_j)-b(p_i))||².
```

This identity follows from the sum of pairwise squared differences being m times the sum of deviations from the mean. It is not a new algorithm claim. The published VisualDebias calibration uses per-observed-pair weighting (not this multiplicity correction); overlapping coverage of four tiles creates six pair observations, so the two objectives differ when multiplicity varies. A useful future comparison is to normalize edge counts by global patch multiplicity, preserve identical connected-component gauges, compare train-scene leave-one-out residual and same-content retrieval on new untouched scenes. If the normalized least-squares control accounts for the benefit, report this plainly. Do **not** adjust the ongoing frozen cross-backbone protocol or optimize on the previously inspected test images. Strong differentiation must be measured in a real limited-resource use case rather than asserted as theoretical novelty.
