# VisualDebias v0.6.0rc1 · release readiness and independent-review gaps

Status: **research release candidate**, not a production-stability or funding-award claim. The first thirteen internal research/engineering phases test hypotheses and retain negative gates rather than repeatedly tuning the same locked evaluation.

## What is delivered

1. Optional overlap calibration on aligned frozen feature tiles and diagnostic tooling.
2. Immutable spatial normalized and raw/sparse compressed arrays with explicit representation, masks, coordinates and integrity checking.
3. Bounded ROI/row access, standard Xarray/Dask backend, CPU reconstructed ranking and adaptive collection access. A native Faiss integration example and optional PyTorch packed-row device ingestion.
4. No-weight examples, cross-platform source/wheel CI, tests, documented actual upstream μSAM, Slideflow and AnomalyDINO probes. The prior public source PR11 head `969f1055928764b373cab5e6286fce4c9408c0ca` installed via a completely new Windows Python 3.12 venv using `pip install ".[tiles,arrays]"` from an anonymous checkout: pip check, registered Xarray/Dask ROI, sparse quickstart and both CLI entrypoints passed outside the source working directory. The updated package source and metadata at candidate head `98ff93d5082d644b557de642efe6b5a41c271f3c` were fetched from the public repository into a separate clean worktree and built as `visual_debias-0.6.0rc1-py3-none-any.whl` (76,142 bytes, SHA-256 `f9393a1276757a0a30eb2a348cd13f01f284b7d4fe172e77cfefa4f334037039`). Installing the wheel in the isolated venv, outside the checkout, passed pip check, exact package version, both registered array engines, Xarray/Dask ROI, both CLI help entrypoints and the synthetic position-field demo. The follow-on change to this report is documentation only. Build hashes are provenance checks for this observed build, not a deterministically reproducible wheel promise.
5. 92 local tests on the candidate code, including actual RTX GPU parity. No hardware claim beyond measured device. Aggregate real experiments, pinned protocols and limitations are public; no source feature banks/weights are redistributed.

Source audit at the updated candidate head: 262 tracked files (PR11 head was 260), text-based Python/Markdown/JSON/YAML/TOML/CFF, two SVG diagrams and license/ignore files. Largest tracked object is ~82 KB aggregate JSON; heuristic token/private-key scan yielded no hits, and all local relative links in the revised documentation resolved. PR11 earlier also passed a project-local absolute path scan. This is not a comprehensive independent supply-chain or licensing audit. Code here uses Apache-2.0; dependencies, model sources, weights and datasets remain under their own terms. Users obtain them separately.

## Claims retained / claims stopped

| Stage | Strongest supported conclusion | Stopped or unestablished claim |
|---|---|---|
| Position field | 65.68 vs 61.10% matched mean on 10 independent narrow-overlap aerial cases, plus narrow replication | No broad geometry/segmentation/reliable large gallery or arbitrary wider-overlap advantage. |
| SpatialPQ | 12–16× selected normalized embedding cache profiles, exact compressed-domain ranking; physical range bytes reduced in certain settings | Original nearest-neighbor exactness, universally faster dense scan, and general model transfer. |
| Raw storage | Multiple real upstream workflows retain useful fidelity and reduce actual storage; INT8 high-recall multi-map systems workload | Raw magnitude not interchangeable with normalized features; INT4 lower bit-width sometimes unsuitable; rare segmentation and industrial error shifts. |
| Original exact refinement | Verified bounds recover original top-k when original archive kept | Failed pre-frozen speed gate vs lossless Zstd; not added to product. |
| Scale | 1.36M previously tested genuine features, physically materialized 10M stress rows; bounded exact-in-reconstruction query | 10M independent imagery, general vector database superiority; Zarr and native Faiss SQ8 have real advantages. |
| GPU | Same-code direct packed device ingress reduces measured CPU-decode-to-GPU pathway cost, elementwise row parity | GPU memory higher; FP16 NPY faster in comparison; subsequent [C550 slice evidence](metax_c550_validation.md) is limited to synthetic row ingestion, not broad accelerator support. |

Detailed protocols: [Phase 8](phase8_validation.md), [Phase 9](phase9_exact_refinement.md), [Phase 10](phase10_anomalydino.md), [Phase 11](phase11_scale.md), [Phase 12](phase12_device_rows.md), [prior broader model validation](comprehensive_validation.md). Workload-reused scale and device parity are systems tests, not additional independent task generalization.

## Funding readiness: internal assessment, not an official score

The [2026 organizer results](https://www.metax-tech.com/ndetail/12707.html) describe five weighted dimensions and a second round of 117 scored submissions (24 key-level, 33 basic-level). [CCF roadshow descriptions](https://www.ccf.org.cn/Media_list/cncc/2026-10-17/940916.shtml) emphasize actual software/accelerator integration and reusable ecosystem work. This is evidence of criteria, **not a numerical winning cutoff**. No 2027 call is assumed by this review.

| Dimension | Max | Estimated readiness range | Main gap |
|---|---:|---:|---|
| Technical value | 30 | 20–23 | Coherent infrastructure with measured benefits, but conventional group quantization and portable torch arithmetic are not novel kernels; no broad algorithm superiority. |
| Feasibility | 25 | 20–23 | Working source, realistic upstream probes and tested interfaces; additional independent install/user support still valuable. |
| Open-source impact | 20 | 8–12 | Available and reproducible source, documentation and examples; no verified external usage/impact. |
| Community potential | 15 | 6–9 | Real cross-application opportunities and contribution path; no verified community participation or upstream maintainer adoption. |
| Ecosystem contribution | 10 | 3–5 | Compatible standard frameworks and useful feature-cache abstraction; at the original 28 Dec assessment, domestic accelerator validation and upstream contributions were missing; the subsequent 29 Dec C550 result addresses a specific configuration. |
| **Total (subjective range)** | **100** | **57–72** | The range is an internal judgment, neither an official score nor an award probability. |

The evidence warrants a serious early-stage AI Infra candidate, especially for storage, local feature access and device ingestion. It does **not** establish that this repository exceeds all funded projects or reaches the strongest projects' demonstrated use/maintainer ecosystems. Some selected teams have explicit domestic-hardware work, deployed tooling or mature communities; no like-for-like official ranking is available. To increase competitiveness without scope creep:
- Completed 29 Dec: one authorized C550 slice, real hardware identity, no-weight correctness smoke and paired synthetic ingestion latency. See [actual C550 evidence](metax_c550_validation.md). Remaining gap is broader downstream and independent reproduction, not an obligation to rent more hardware.
- Document two genuine independent adopters or external reproducers and concrete feedback. A maintainer-facing integration proposal and repeatable example help; do not misrepresent local upstream probes as external adoption. Do not publish others' data.
- Keep the core spatial raw/normalized distinction, not chase generic ANN or new unsupported model families. For pure vector tasks recommend mature indices when they win. Mirror to GitLink only if and when required and authorized.

## Paper feasibility

A plausible engineering/system paper contribution is a **spatially addressable cache for frozen visual feature workflows**, with representation selection by application fidelity, coordinate/sparsity preservation, access routing, and bounded device ingress. A strong manuscript must quantify memory/disk/I/O and task fidelity against lossless Zarr, raw NPY and native compressed Faiss; currently the latter sometimes wins. Avoid claiming a new group-affine quantizer, guaranteed original nearest neighbors, or a universal fix for vision model location bias. Separate independent application cohorts from reused systems workloads and publish adverse experiments. A conference/journal-level novelty claim or acceptance cannot be certified from internal experiments. Additional external reproduction and actual domestic accelerator data strengthen the systems story more than additional parameter tuning.

## Next decision

The release candidate is a maintainable starting point for grant preparation, not proof of selection. Existing public repository + Apache-2.0 code, versioned metadata, simple no-weight demo and evidence index reduce onboarding risk. Preserve an active feedback path; avoid registering or spending on external compute without approval. Actual MetaX is optional for local functionality but materially improves AI Infra relevance; the subsequent C550 slice result is documented separately. The original 28 December subjective score remains dated and is not an official or updated ranking.
