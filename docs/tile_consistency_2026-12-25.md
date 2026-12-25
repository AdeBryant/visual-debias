# Real large-image overlap consistency pilot — 2026-12-25

## Motivation and scope

A concrete application of positional field correction, inspired by [FeatSharp (ICML 2025)](https://proceedings.mlr.press/v267/ranzinger25a.html), [its source](https://github.com/NVlabs/FeatSharp) and [DINOv3 official sliding-window prediction blending](https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/segmentation/inference.py). FeatSharp learns a tiled bias buffer and upsampler; our pilot only uses frozen features and exact overlaps. No FeatSharp code or weights copied, no claim of full method comparison. Large-image tiling can change a fixed world patch's position within a crop and its visible context; correction should help without flattening actual content or requiring extra deployment encoder calls.

Source: Volodymyr Mnih, *Machine Learning for Aerial Image Labeling*, University of Toronto, 2013, [official Massachusetts Buildings dataset](https://www.cs.toronto.edu/~vmnih/data/). Downloaded exact 3 predeclared train images (22678915_15,23278885_15,23878915_15, spread in filename index) and all four official validation images (22978945_15,23429155_15,23579050_15,23728930_15) and masks from author host; not test images. Each original RGB TIFF 1500×1500, masks exactly RGB black/red. Crop top-left1488×1488 to patch multiple, 93×93 cells (no resizing). Ignore only patches >=99% pure-white RGB as a conservative missing-image mask in both classifier/evaluation, documented (two train scenes include wide white areas). Field fit uses RGB features and overlap mapping only, no building labels. Three train and four official val scenes, not independent cities or whole benchmark. Raw image and label hashes in local aggregate evidence; not uploaded.

## Frozen comparison

B/16 verified frozen model, 768×768 tiles (48×48 cells). Layout A origins {0,24,45}², B {0,23,45}², C {0,20,45}². A/B calibration uses 14 unique tiles per train image, no extra deployment encoder calls; C layout not used to fit. Per-position graph edges are exact same global patch observed in different crops. Aggregate differences weighted by observation counts (exclude no-data patches), solve connected graph incidence LS with zero-mean per connected component; actual connected 2304 sites, relative residual .2123. Compare BFD-pos averaged from the very same 14 tiles, matched-RMS BFD, rank20 blank projection, same RMS spatial shuffle, raw uniform/taper. Strictly positive half-sample sine² taper; no uncovered patch. Train fixed same 4352 class-probe samples (chosen once from train labels, up to1024/class/scene) for separate balanced logistic heads, C=1,max_iter150. Train layout A only. At validation evaluate labels at actual pixel resolution from bilinear patch logits and threshold0 for layout A/B/novel C, near internal layout-A tile boundaries ±1 grid cell, plus raw-uniform-head transfer without retraining. No val label used for calibration/head training. Report image-macro building IoU/F1, cross-layout cosine drift at exact co-registered cells, wrong offset4 control, prediction disagreement, individual scenes.

## Results

| Method | Overlap A drift | Novel C overlap drift | Stitched A–C drift | A building IoU | C IoU | A seam IoU |
|---|---:|---:|---:|---:|---:|---:|
| raw uniform | .20698 | .20522 | .01153 |31.64%|31.67%|31.45%|
| raw taper | .20698 | .20522 | .00352 |31.29%|31.26%|31.05%|
| blank uniform | .07158 | .06996 | .00510 |31.84%|31.89%|31.46%|
| blank taper | .07158 | .06996 | .00148 |31.64%|31.62%|31.27%|
| BFD-pos uniform | .05950 | .05871 | .00517 |31.30%|31.46%|30.79%|
| RMS-matched BFD | .05949 | .05870 | .00517 |31.31%|31.46%|30.79%|
| Graph uniform | **.05717** | **.05762** | .00533 |31.82%|31.80%|31.56%|
| Graph taper | .05717 | .05762 | .00339 |31.54%|31.43%|31.56%|
| Shuffle uniform | .30627 | .30474 | .03873 |31.58%|31.62%|31.30%|

Graph decreases raw within-overlap feature drift **72.4%** on layout A and **71.9%** on unseen C, with wrong-offset drift .16287→.16635 (not collapse). Equal RMS shuffle severely worse. But BFD from same calibration decreases drift comparably (71.3%/71.4%); graph's additional improvement only .00232/.00108 absolute. Graph uniform semantic IoU essentially tied with raw/blank, +0.17pp vs raw (per-scene mixed). Strong straightforward blank taper gives lower cross-layout drift; graph-taper barely beats raw taper and has **more** prediction disagreement .00542 vs .00448. With common frozen raw head, blank uniform 32.52% and graph 31.85% vs raw31.64. No meaningful task performance superiority. Significant positional seam signal exists, but established BFD/projection/blending largely explains its removal. Strong enough to justify one practical retained-data **efficiency and calibration-scarcity** comparison, not a release claim.

Next: freeze actual 4-tile minimal-overlap layout (two per axis origins0,45, overlap3 tokens) vs prior 9-tile dense overlap, same classifier and label protocol. Assess whether correction preserves accuracy/consistency with fewer encoder calls compared to raw/blank/BFD at same budget; if raw low-overlap already sufficient, no efficiency claim. Also assess **single calibration scene**, each of three predeclared training scenes separately (no cherry-picking) to see whether graph matched-content calibration has genuine advantage over mean-field estimation at scarce data; same extraction/tile budget and matched RMS. Keep validation independent of field fit, and no official test. Only a reliable practical advantage would justify expansion to another domain or an actual project. No SPair holdout touched.

36 unit tests pass; actual full pipeline 47.41s (training/validation encode, field and heads, not per-method latency). Local result SHA256 `d37f71c83da8c62ba210023952c74790e1802090791ad242f2091d4b24bd5bbe`. No third-party data/weights uploaded.
