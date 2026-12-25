# DVT shared-backbone development comparator v1 — 2026-12-25

This directly addresses the stronger prior-art comparison in
[comparator scope](comparator_scope_2026-12-25.md). Freeze before weights are
loaded or real data evaluated. Use only established three training and four
previously inspected aerial validation images. No official test, sealed
DIV2K cohorts or new target data access. Evaluation is development-only.

**Published reference** [Denoising Vision Transformers, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11504.pdf).
The [authors' repo](https://github.com/Jiawei-Yang/Denoising-ViT) is MIT. Pinned
commit `82704df9ba253c9696dcf3a8239434e3cbacf19d`, external local files
`dvt/models/online_denoiser.py` git blob
`a4ca62e27e063a5d69522a9eb04c119c35985ffd`,
`dvt/models/vit_wrapper.py` blob
`adf0e3d71467b4273e49712a3855c709ac048f77`,
`LICENSE` blob `0fff81681d3d8545ad999c2d1297959900461b7c`.
Two files from that source can be imported with a local namespace-package path,
or use a checkout (avoid unrelated training/CUDA extension dependencies).
Do not package their source or redistributed checkpoints.

Separately obtain the exact public [timm DINOv2-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/blob/main/model.safetensors)
88.2MB safetensors (Apache-2.0, SHA256
`04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`)
and [author VOC DVT checkpoint](https://huggingface.co/jjiaweiyang/DVT/blob/main/voc_denoised/vit_small_patch14_dinov2.lvd142m.pth)
9.21MB (model card MIT, SHA256
`c066cf26c8f7ad78666ee8ebbb4d299223ffcadd1485acc4d590dc710b322eb7`).
Explicit local files; no automatic download or HF hosted compute. Check SHA
before loading, tensor-only `torch.load(weights_only=True)`, strict
`checkpoint["denoiser"]` state dict. Fail closed if mismatch. Frozen
timm 1.0.8 / torch 2.3.1 local compatibility; random-weight CPU shape smoke
verified 1×384×37×37 → 1×37×37×384, 2,300,160 DVT parameters; not performance
or pretrained loading evidence. Use `--preflight-only` to verify real weight
load and zero input (no data accesses).

## Shared setup and controls

Native 518px tiles, 37×37 tokens, patch14, authors' final normalized layer
output before per-vector L2. ImageNet RGB mean/std; no resize. Apply official
DVT one-block denoiser directly to raw LayerNorm feature maps with its
37×37 learned positional map, then L2-normalize. Other arms take the *same*
raw feature map, L2-normalize then apply blank rank20, overlap-field and
same-budget centered position mean matched to field RMS. No DVT re-fit or
target tuning. Train graph on 3 original RGB aerial train scenes, center
994px square (71×71 tokens), 9 origins {0,15,34}², one connected component
by geometry (actual masks checked); no labels. DVT was trained on VOC and
has prior learning; compare performance and inference cost but explicitly
different acquisition/training budgets. Do not treat full DVT as a zero-training
equal-data baseline.

For four old validation scenes: native centered horizontal and vertical
pairs, shift34 tokens (3-token overlap, primary), shift29 (8-token overlap,
secondary), exactly same all valid target gallery and deterministic ≤128
valid physical-patch queries per direction; no coordinate pruning. All
methods share one raw encode per crop pair. Report every mode image-macro
exact and within-one-token, per-image and counts. Measure correction-only
latency median/P90, 5 warmups+20 synced repeats on a preloaded raw calibration
tile: L2 raw, guarded CUDA graph, official DVT+L2. Model/field already
resident; no end-to-end inference or training time claim.

Development screen for a later independent direct comparison: graph
primary ≥2 pp above equal-RMS mean and at least blank, and within 2 pp of
DVT (or better). If DVT wins beyond this, still report actual accuracy/time
tradeoff; no SOTA claim. If graph loses its own simple controls, do not
pursue this model family just to get a positive number. Do not retune
based on the seen development data; fresh protocol and target cohort needed
for any independent claims.
