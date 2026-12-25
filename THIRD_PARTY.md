# Third-party resources and provenance

Only original VisualDebias source is distributed under [Apache-2.0](LICENSE).
No dataset images, raw annotations, model checkpoints, trained external helpers,
private cache, or third-party implementation is bundled. Dependencies installed
by users retain their own licenses; check their upstream distribution terms.
The core `NumPy` package and optional `SciPy` fit, `PyTorch` adapter and research
scripts can be installed independently as described in the README.

| External resource | Role and boundary |
|---|---|
| [DINOv3](https://github.com/facebookresearch/dinov3) | Optional official source and separately authorized local checkpoint. Meta's own model/code license applies; no redistribution in this repository. DINOv3 is not preinstalled by the core. |
| [DINOv2](https://github.com/facebookresearch/dinov2) / [timm DINOv2-S](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) | Optional comparative backbone; upstream licenses/model card apply. Verify the exact safetensors digest in comparison protocol. |
| [DVT](https://github.com/Jiawei-Yang/Denoising-ViT), [authors' weights](https://huggingface.co/jjiaweiyang/DVT) | Published MIT reference code and declared MIT checkpoint. A separate local pinned source and explicitly obtained checkpoint may be used for same-backbone development comparison; not copied into the VisualDebias package. |
| [FeatSharp](https://github.com/NVlabs/FeatSharp) | Relevant research; NVIDIA Source Code License-NC is not the project's Apache license. No FeatSharp source or weights incorporated. |
| [INSID3](https://github.com/visinf/INSID3), [BFD](https://arxiv.org/abs/2601.05328) | Scientific comparators and motivation. Our separately implemented blank projection and matched-RMS position mean are controlled ingredients, not a complete reproduction of every published method. |
| [Massachusetts Buildings](https://www.cs.toronto.edu/~vmnih/data/), [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/), [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/) | External research data with source-specific conditions. Use permitted local copies and exact dataset/protocol hashes. DIV2K expressly states academic research purpose. No data or raw feature outputs redistributed here. |

No dependency notice in this file grants permission to use a third-party asset.
See each frozen protocol and [comparison scope](docs/comparator_scope_2026-12-25.md)
for actual tested subsets, exact digest and limitations. The repository's public
license does not override upstream license restrictions or data rights.
