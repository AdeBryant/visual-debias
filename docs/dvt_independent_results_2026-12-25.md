# Independent DVT same-backbone comparison — 2026-12-25

**Primary gate NOT met.** The overlap graph exceeds the actual author DVT denoiser on this specific paired exact-content benchmark, but the improvement over the equal-energy position mean is below the frozen 2 percentage-point threshold, and standard fixed-effects least squares matches or slightly exceeds the graph. Do not interpret this as general DVT superiority or affirmative independent cross-family proof of the graph weighting.

## Frozen protocol and provenance

[Protocol](dvt_independent_protocol_v1.md) frozen at `f3c56ebb6a9e24a291c36a7de1cc9fcf7c97e10b`. The script `scripts/probe_dvt_independent.py` git blob `d792054326d3dd99100aa6628a2745cf4f6ced92` matched the executed file. Official ten new DIV2K HR image members (suffix 8; none overlap with suffix 1, 6 or 3 cohorts) were CRC-verified from the original archive; all ten SHA-256 values were rechecked against the result. Calibration is limited to three aerial RGB train images, nine native 518-pixel origins at {0,15,34}², DINOv2-S/14 37×37 grid; no natural scene fitting or tuning. Author DVT MIT source and VOC checkpoint were verified as in the [development report](dvt_shared_backbone_development_results_2026-12-25.md). DVT received the same unnormalized LayerNorm backbone features followed by L2 normalization. Training budgets are not identical: DVT is a previously trained author denoiser, the graph here is a small calibration on three different images.

Run includes all 10 images and 20 feasible orientations at both shifts: 4,440 directed queries at shift 34 (3-token overlap, including both directions), 5,120 at shift 29 (8-token). Full candidate grid; physical correspondence used only for evaluation. Per-image macro average. Graph connected, 1,369 position nodes, 39,672 matched observations, calibration residual 0.28752 and field RMS 0.3076352180878749 (reproduced development). Standard fixed effects RMS 0.305643 and relative residual 0.29646; it uses ordinary 1/m pair weighting, not a proposed new optimizer.

## All methods and both overlaps

| Method | 3-token exact | 3-token near1 | 8-token exact | 8-token near1 |
|---|---:|---:|---:|---:|
| Raw DINOv2-S | 17.95% | 27.68% | 39.26% | 46.99% |
| Blank rank-20 | 27.70% | 41.82% | 47.91% | 57.38% |
| RMS-matched position mean | 26.35% | 39.39% | 45.63% | 54.53% |
| Overlap graph | 28.06% | 40.74% | 46.56% | 55.35% |
| Author DVT VOC denoiser | 23.24% | 37.55% | 40.06% | 50.63% |
| Standard fixed effects (1/m) | 28.15% | 40.77% | 46.66% | 55.35% |
| Fixed-effects RMS-matched mean | 26.35% | 39.39% | 45.66% | 54.61% |

Primary exact graph–mean **+1.7117 pp** (9 wins, 1 tie); graph–blank +0.3604 pp; graph–DVT +4.8198 pp; 10 images. The latter three conditions pass, but the first misses the required 2 pp. Fixed effects exact 28.1532% vs graph 28.0631%, so no unique advantage of graph weighting on this cohort. Within-one-token blank is better at both shifts. Secondary graph does not improve on blank: −1.3477 pp exact. The secondary result does not rescue the primary.

### Per-image exact results
| DIV2K image | Graph 3-token | Mean | DVT | Blank | Standard FE | Graph 8-token | Mean | DVT | Blank | Standard FE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0808 | 36.94% | 36.26% | 39.41% | 36.49% | 37.84% | 63.28% | 63.09% | 63.09% | 64.84% | 63.67% |
| 0818 | 31.76% | 28.60% | 22.07% | 29.28% | 31.08% | 50.00% | 47.07% | 39.65% | 50.20% | 49.41% |
| 0828 | 8.11% | 6.08% | 8.11% | 12.16% | 8.56% | 17.97% | 15.04% | 14.45% | 20.31% | 18.16% |
| 0838 | 11.04% | 10.36% | 8.11% | 10.14% | 11.04% | 26.37% | 24.02% | 16.99% | 28.71% | 25.98% |
| 0848 | 32.66% | 28.60% | 23.42% | 33.33% | 33.56% | 48.63% | 48.24% | 36.13% | 50.39% | 49.41% |
| 0858 | 36.71% | 34.01% | 33.11% | 34.91% | 36.71% | 61.33% | 60.55% | 57.23% | 61.33% | 60.94% |
| 0868 | 28.60% | 28.15% | 23.42% | 30.41% | 29.73% | 51.76% | 49.80% | 43.75% | 51.17% | 51.76% |
| 0878 | 21.17% | 20.05% | 16.22% | 19.59% | 20.27% | 38.28% | 40.23% | 31.05% | 39.06% | 38.67% |
| 0888 | 35.36% | 33.11% | 27.25% | 33.11% | 35.14% | 48.24% | 49.41% | 41.60% | 51.95% | 48.83% |
| 0898 | 38.29% | 38.29% | 31.31% | 37.61% | 37.61% | 59.77% | 58.79% | 56.64% | 61.13% | 59.77% |

Complete direction-level, image-level and near-one metrics, data digests, model/source digests and counts: [aggregates](../benchmarks/dvt_independent_v1_aggregates.json). Raw local JSON SHA-256 `5bf00e64b68462eb1b9f58e856838cbcf832fcc14e285cbd7427691977573bf3`.

## Engineering-only postprocessing timing

Resident 37×37×384 tile, CUDA synchronized, five warmups and 20 timed repetitions; no encoder, fitting, copying, disk or end-to-end work. RTX4080 SUPER. Raw normalize 0.06795 ms median / 0.07459 P90; graph subtract+normalize 0.71495 / 0.94703 ms; official DVT + L2 0.87460 / 1.04211 ms. CPU/GPU max absolute parity 4.30e−8 for graph. Do not claim end-to-end speedup, training efficiency relative to DVT, or general downstream performance.

## Decision

Keep this test sealed; no further method or parameter selection on it. The actual public DVT comparison is informative but the independent cross-family threshold failed. Retain prior independently demonstrated DINOv3 narrow-layout quality/resource results with their stronger fixed-effects and amplitude controls. Limit supported recipe to its validated layout and encoder, and emphasize reusable preflight, controlled fields, evaluation and memory-bounded mosaic tooling. No broad semantic matching, blind registration, segmentation or automatic geometry selection claim.
