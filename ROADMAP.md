# VisualDebias roadmap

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
