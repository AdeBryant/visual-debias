# VisualDebias roadmap

## Current status — 2026-12-28

The project has evolved beyond the narrow position-calibration hypothesis into spatial visual feature infrastructure. The v0.6.0rc1 candidate includes normalized SpatialPQ and raw/sparse feature arrays, standard array integrations, adaptive collection access, actual third-party workflow probes, physical scale and PyTorch device-side ingress. [Release readiness and next priorities](docs/release_readiness_v0.6rc1.md) supersede the historical implementation estimates below. Independent external adoption and MetaX device verification remain unestablished; prioritize genuine adopter feedback and hardware verification before claiming ecosystem impact.

---

## Historical development plan (retained)

Status date: 2026-12-25. The technical release candidate is v0.1.0. The dates below are estimates, not promised benchmark improvements or public adoption.

| Milestone | Deliverables and acceptance criteria |
|---|---|
| M1 · Release and onboarding (week 1) | Apache-2.0 source, clean installation, synthetic walk-through, benchmark manifests, visual workflow, tests, contribution guide; verify public repository availability. Do not redistribute model or dataset assets. |
| M2 · Scientific robustness (weeks 1–2) | Freeze additional protocols before running; compare raw, projection, matched-RMS position mean, and genuinely comparable stronger approaches. Examine at least one other backbone or independent application dataset, with scene-disjoint calibration and evaluation, multiple tile layouts and error cases. Keep original confirmatory tests unchanged. |
| M3 · Real workflow (weeks 2–3) | An end-to-end large-image feature matching/mosaic example, plus an independently evaluated industrial or microscopy/high-resolution application if lawful data and a useful task are available. Demonstrate downstream benefit or a meaningful resource tradeoff rather than just feature drift. |
| M4 · Engineering (weeks 3–4) | Memory-bounded processing and timing/peak-resource benchmarks, CPU and existing PyTorch backends, portable install, regression tests, public examples. Publish only verified support claims. |
| M5 · Project readiness (weeks 4–6) | Evidence package aligned to the published seed-fund criteria: real technical contribution, feasibility, reproducible package, contribution path, honest external usage and hardware evidence. Prepare demonstration and application draft, review relevant official calls and GitLink requirements. Only claim actual independently verified adoption or accelerator support. |

## Guardrails
- Scope: frozen visual foundation-model embeddings from aligned overlapping tiles. No broad claims about semantic matching, geometric registration, or arbitrary model position removal.
- Independent results are not tuning sets. Pre-register additional holdout protocols, report all planned variants and failures, use image-level aggregation and matched resource controls.
- Use only legally obtainable local checkpoints and imagery. Source is Apache-2.0; upstream resources have independent terms.
- If a generalization or application gate fails after a small set of well-motivated alternatives, narrow the supported scope or retire that hypothesis rather than tune the locked evaluation. Do not claim award success or external use without evidence.
- This roadmap is an implementation plan, not an assurance that any particular fund or competition will select the project.

### First downstream-use gate (M3)

Known-origin mosaics already obtain spatial correspondence from tile coordinates; coordinate-withheld retrieval gains alone do **not** prove better stitching. Use the same cached independent feature tiles and fixed origins for a 2×2 comparison: raw versus overlap-calibrated fields, each with uniform versus tapered averaging. Keep the encoder, calibration field, tile layout, training labels, classifier protocol, masks and resource budgets fixed. Measure coverage, seam/interior downstream error, overlap feature discontinuity, end-to-end runtime and peak memory. Existing aerial test results are an engineering diagnostic (already examined), not a new independent confirmation. If a clear downstream gain or resource advantage is found, freeze it and confirm on a new held-out application dataset before making a product claim. If neither improves, report that negative result and retain the demonstrated feature-retrieval application rather than claiming stitching improvement.


## Verified progress and decision gates — 2026-12-25, 13:29 China time

- **M1 substantial progress:** public Apache-2.0 repo, independent anonymous install/wheel, diagram, full synthetic CLI workflow, actual `plan-grid` and DINO adapter `--plan-only` checks. Fresh anonymous Windows clone at `76ee6c8bdc1a8ffb99bb8799f1f561eb5b717524`: 49 tests passed. A tagged release and wider platform checks are still unfinished.
- **M2 limited replication pass:** independent complementary-DIV2K S45 passed the pre-frozen criteria (+2.68 pp vs energy-matched mean; 8/10 wins); B45 positive +1.33. Both 8-token-overlap variants lose to blank. [Full results](docs/cross_backbone_replication_results_2026-12-25.md). Two DINOv3 sizes, not two architecture families. Keep both sets sealed. Compare with stronger matched controls and new use-case data, not additional tuning on these tests.
- **M3 narrow use case, no known-origin segmentation win:** [diagnostic](docs/known_origin_and_translation_diagnostic_2026-12-25.md) reports null seam improvement, no decisive feature-only blind translation advantage over position mean. Retire that claim. Explore a practical cached-feature search across multiple overlapping tiles and unrelated distractors where coordinate metadata is intentionally unavailable to ranking but preserved only for evaluation; compare raw, blank, matched mean and graph with exactly the same large candidate pool, positive-query retrieval and legitimate no-match queries. Use training/development scenes to examine feasibility; lock new independent data and meaningful criteria before confirmation. If a meaningful operational advantage is not obtained, narrow the project to honest diagnostics/resource tooling rather than promising reliable registration or segmenting images. Revisit expensive industrial datasets only if a credible use case supports it.
- **M4 engineering pass on current baseline:** [striped output](docs/striped_mosaic_2026-12-25.md) achieves bounded working memory; synthetic 312×312×768 aggregation peak RSS -94.6%. [Calibration geometry](docs/tile_api.md#plan-calibration-geometry-before-encoding) prevents an underdetermined setup before encoding; 4 sparse corner crops produce 2,025 components, but 9 carefully staggered crops can geometrically connect. Connectivity ≠ calibration quality. Validate minimal-crop performance on training/validation and fair matched budgets, not the locked confirmatory cohorts.
- **M5 remains open:** no promise of award, tagged release, external user traction, or MXMACA compatibility. Strengthen the empirical case and assemble transparent application evidence once realistic use is verified.

### 14:24 update: cached gallery and calibration resource gates

- **Cached multi-tile development diagnostic completed, failed gate.** [Result](docs/cached_gallery_development_results_2026-12-25.md): expand from 2,304 to 16,128 candidates, hot same-image and unrelated distractors, eligible duplicate true tokens accepted, three absent groups. Graph small-pool 69.10% vs matched mean 65.89%; large-pool 46.27% vs 46.88%, accepted correct 9.46% vs 13.41%, same-image near absence false accept 13.96%. Both preregistered gates fail; no fresh large-gallery cohort or automatic registration promotion. Preserve only demonstrated narrow-pair utility. This does not invalidate the earlier locked independent pair tests.
- **Distinct resource hypothesis passed development screen.** [Calibration budget result](docs/calibration_budget_development_results_2026-12-25.md): 9 B-layout crops vs 14 union crops, all real masked components connected. Edge exact retrieval 81.23% vs 64.75% on four previously viewed validation scenes, same-budget mean 40.99%; standard fixed-effects 80.10%. Crop geometry and field RMS changed; not proof of causal benefit or new optimizer. [New independent resource protocol](docs/calibration_resource_replication_protocol_v1.md) freezes unused DIV2K IDs, amplitude-only controls and timed 27/42-crop calibration. It is pending execution. Do not claim resource release until verified diagnostic and independent gates are met.

### 16:27 update: independent narrow-layout resource gate and public CI

The [third independent ten-image replication](docs/calibration_resource_replication_results_2026-12-25.md) passed both quality and measured resource gates: B9 64.34% vs full14 49.02%, 10/10 wins, 4.761→1.997 s separately timed encoder+fit. At 8-token overlap B9 deteriorates to 23.61% vs blank66.89%; do not recommend outside validated narrow grid or claim automatic layout selection. Standard fixed effects 62.75%, and amplitude controls documented. [Cross-platform CI](https://github.com/AdeBryant/visual-debias/actions/runs/51754123194) 4/4 Windows/Ubuntu × Python3.10/3.12 passed; original PyTorch optional parity verified locally. Changelog, citation, third-party provenance, issue templates and package metadata added. DVT shared-DINOv2 [development protocol](docs/dvt_shared_backbone_development_protocol_v1.md) frozen: exact official MIT code and random-weight shape verified on Windows; actual checkpoint acquisition and strict pretrained smoke still pending. Continue strong-reference comparison, careful practical scope and realistic evidence pack; not a final award-ready declaration.

### 16:34 update: real official DVT comparator

Both public checkpoint digests and pinned author MIT source verified, strict pretrained load passed on the local Windows GPU. In the [shared DINOv2-S development diagnostic](docs/dvt_shared_backbone_development_results_2026-12-25.md), 3-token exact graph40.32%, matched mean37.95%, blank29.62%, actual DVT23.99%; graph postprocessing median0.683ms vs DVT+normalization0.877ms on a preloaded tile. Four previously inspected images, not independent or general DVT superiority. The [fresh independent DVT protocol](docs/dvt_independent_protocol_v1.md) is frozen and the fourth ten-image cohort is being fetched. CI metadata rebuild run [51754362738](https://github.com/AdeBryant/visual-debias/actions/runs/51754362738) also passed. Next product work: expose and document a **user-chosen** exact native-crop 9-origin narrow-overlap recipe in the DINOv3 adapter without proposing untested automatic selection or broadening the scientific claim.

### 20:30 update: independent same-backbone DVT comparison

[Locked DINOv2-S results](docs/dvt_independent_results_2026-12-25.md): 10 new DIV2K images, 4,440 narrow directed queries, all hashes checked. Graph 28.06% exact vs DVT 23.24%, blank 27.70%, energy-matched mean 26.35%, and standard fixed effects 28.15%. **Primary gate failed** (+1.71 pp vs matched mean, below required +2 pp); wide-overlap graph46.56% vs blank47.91%. No tuning on this test or general DVT superiority. The tested narrow DINOv3 resource recipe remains supported independently; concentrate on reproducible user-chosen recipe and diagnostic/resource engineering, not chasing retrieval scores on seen cohorts.

### Native crop recipe and real CLI verification

[Explicit 9-crop workflow](docs/native_crop_recipe_2026-12-25.md) now works through adapter preflight, actual DINOv3-B feature extraction, calibrate, audit and memory-bounded stitch. Three real training images, 27 crops, 108 overlaps and 62,231 matched observations; RMS 0.5312393256 (difference 2.35e−10 from earlier script), 56/56 Windows local tests. Old development scene smoke test only; no further independent data accessed. M1/M4 practical reproducibility improved. Next finish release acceptance and evidence pack: check CI, clarify actual capability vs application claims, investigate verifiable source release/tag and registration fit; no fabricated community/ecosystem evidence.

### Real cached-tile resource and seed evidence

[Real four-crop memory benchmark](docs/real_mosaic_resource_2026-12-25.md) uses fresh Windows processes, equal-format NPY writes, three alternating runs: 337.07→119.82 MiB peak working set (−64.45%), 0.308→0.260s load/aggregate/write, exact array and coverage parity. Actual DINOv3 cached tiles; no encoder/fit timing or independent accuracy claim. Four-platform [updated CI](https://github.com/AdeBryant/visual-debias/actions/runs/51783835686) passed. [Current seed-project readiness matrix](docs/seed_readiness_2026-12-25.md) distinguishes confirmed public source and technical merits from missing actual external adoption, formal release and domestic hardware. Finish version and clean distribution review and realistic application package; do not represent this as already award-ready at key-project level.

## 2026-12-28 / Phase 8

The storage scope now includes explicit raw/sparse feature arrays as a second representation, not a claim that normalized PQ can substitute for arbitrary activations. See [frozen validation](docs/phase8_validation.md) and [raw API](docs/raw_feature.md). Prior failures remain recorded. Independent external adoption and actual domestic-accelerator validation are still open. Strong controls show why conventional scalar quantization and raw mmap should not be conflated with a novel algorithm or universal speedup.
