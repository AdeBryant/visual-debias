# Backbone scale transfer: DINOv3-B/16 — 2026-12-25

## Why test base

The 2026 preprint [Does Where Matter? Table 12](https://arxiv.org/html/2612.31437v1) reports substantially larger semantic-correction gains on B than S, so small-only failures should not be generalized. Obtained public mirror copies' matching metadata from [xysun917](https://huggingface.co/xysun917/dinov3-vitb16/blob/main/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth) and [jaychempan](https://huggingface.co/jaychempan/dinov3/blob/main/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth); downloaded xysun917 through reachable hf-mirror, size342860279, SHA256 `73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c`, official source architecture/hash prefix. Pinned official DINOv3 source, tensor-only strict load; original Meta license still applies despite mirror labels. Weight stored locally only.

Same 9 calibration/9 other development categories, 108 pairs/778 queries, graph calibration, shifts, geo-aware labels, geometry cases. No new hyperparameter fitted to labels. Extra reference rank 10% (77 dimensions) as paper setting versus 20 fixed dimensions. No claim of reproduction of that paper's exact data, backbone preprocessing or results; its reported numbers are not our target. Raw outputs are naturally different on B.

| Arm | Semantic correct /778 | Pair macro | Geo hits /443 | ±2 aligned drift | Geometry hit16 |
|---|---:|---:|---:|---:|---:|
| Raw |453|51.50%|223|.009964|70.86%|
| Blank projection 20|467|58.17%|216|.008662|72.92%|
| Blank projection 77|456|57.53%|209|.008140|72.34%|
| BFD full|460|57.77%|210|.037320|63.72%|
| BFD pos|455|57.11%|205|.024706|63.63%|
| BFD aug pos|459|56.86%|205|.015678|69.21%|
| Blank centered field|413|48.94%|194|.017332|69.04%|
| Graph field|460|54.01%|214|**.007787**|70.75%|
| Graph shuffle|389|45.77%|184|.087229|35.91%|
| Matched BFD pos|472|59.53%|212|.016102|69.42%|
| Matched BFD aug|470|58.74%|213|.012801|69.76%|
| Matched blank pos|468|57.90%|218|.012791|70.40%|

Scale matters. Graph correction on B reduces shift drift 21.85% and wrong drift .18518→.18992, improves semantic by +7 hits (32 fixes,25 harms), category deletion net range +3..+18, and mean geometric error 14.50→14.27; hit16 essentially unchanged/slightly down. But blank20 gains +14 hits and +2.05pp geometric hit16; matched BFD pos gains +19 hits at cost of geometric deterioration. None improve all metrics uniformly. Graph geo-aware points decline 223→214; blank216. Graph has **consistent across two model scales small-translation feature stability advantage**, not best general correspondence. Do not open holdout purely on this evidence.

## Concrete application direction from code review

[FeatSharp ICML 2025](https://proceedings.mlr.press/v267/ranzinger25a.html) and [implementation](https://github.com/NVlabs/FeatSharp) use tiles and a learned bias buffer; [DINOv3 official sliding-window inference](https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/inference.py) blends overlapping dense predictions; [DINOv3-LWF-Segmentation](https://github.com/GIS-Remote-Sensing-Goettingen/Dinov3-LWF-Segmentation) demonstrates actual large aerial tiled prediction. These are useful clues: distortion from absolute tile coordinates matters when **the same world pixel is encoded in overlapping tiles**. Graph field's exact matched-pixel drift reduction may give concrete stitching/consistency value not reflected in cross-instance PCK. Propose a distinct bounded evaluation: fit a shared offset field from actual overlapping aerial tiles (known pixel correspondences and zero-mean gauge, no semantic labels), compare to raw overlap averaging and tapered blending, standard blank projection, per-position mean subtraction, equal-RMS shuffled field. Evaluate cross-layout consistency on genuinely high-resolution [Massachusetts Buildings](https://www.cs.toronto.edu/~vmnih/data/) validation images and downstream building segmentation using identical linear probe budgets, not just agreement (collapse guard; no official test). Calibration train images disjoint from validation; no model training required for field, no extra inference compared to normal tiles. This is a prospective application; DVT and FeatSharp establish related decomposition/tiling concepts, no novelty claim until existing approaches beaten. More relevant than additional confidence thresholds. Independent semantic holdout remains sealed.

Local result SHA256 `86c10487ca131ce5ed5d711712717c57e6b10cc16cf7ac1753c0c4e5669b334c`; elapsed 78.87s on existing RTX4080 SUPER, includes all controls and encoder, not single-method latency. Script defaults to small, extended base run verified; small 10% added as named future comparator, not yet run in this revision.
