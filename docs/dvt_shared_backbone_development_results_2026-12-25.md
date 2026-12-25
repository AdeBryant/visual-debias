# Direct DVT shared-backbone development comparison — 2026-12-25

[Protocol](dvt_shared_backbone_development_protocol_v1.md) frozen before
actual weight loading at `a524ed512ee471e2c4fa97b799dd8a6e5fdbbf40`.
Both official published checkpoint digests match; the authors' pinned
DVT code and MIT license blob hashes verified. Strict tensor-only DVT
checkpoint load and strict timm safetensors load succeeded. Zero-input
preflight finite 37×37×384. RTX4080 SUPER, timm 1.0.8, PyTorch 2.3.1.
Original model LayerNorm output **before per-token L2 normalization** enters
author DVT; raw and other controls take the same encoded tensor;
same native 518-pixel crop, 37×37 grid, no resize or target fitting.
Three previous training scenes for our 9-crop field and matched mean;
four previously viewed validation scenes. No earlier test cohort reopened.
Graph connected, one component of 1,369 positions; actual field RMS .307635.
1,776 directed 3-token-overlap queries and 2,048 8-token-overlap queries.

| Variant | 3-token exact % | Within 1 % | 8-token exact % | Within 1 % |
|---|---:|---:|---:|---:|
| raw | 13.12 | 14.58 | 30.18 | 31.30 |
| blank | 29.62 | 32.83 | 49.66 | 51.76 |
| matched_mean | 37.95 | 42.45 | 59.96 | 62.55 |
| graph | 40.32 | 44.48 | 62.40 | 65.09 |
| DVT | 23.99 | 27.20 | 40.72 | 43.65 |

Primary graph 40.32 vs matched mean 37.95% (+2.36 pp), raw 13.12%,
blank 29.62%, author-published DVT checkpoint 23.99% (+16.33 pp).
Three of four scenes improve versus matched mean, four of four versus
DVT. The development screen for a genuinely fresh direct comparison
passes. This is **not an independent or general DVT superiority claim**:
DVT targets broadly useful dense features and was trained on VOC; our
field is specific to aligned narrow tiles and fitted on aerial RGB.
Different training access and budgets, same encoder and evaluation gallery.
At 8-token overlap the DINOv2-specific field also improves vs mean in this
development sample; this does not override the failed 8-token result on
DINOv3-B9.

Correction-only timing, preloaded raw 37×37×384 tile, synchronized 5 warmups
+20 repeats, same GPU. DVT includes L2 normalization, graph guarded CUDA
adapter, no additional encoder pass. Graph adapter max absolute error
vs CPU result 4.30e−8. Not end-to-end inference latency.

| Postprocess | Median ms | P90 ms |
|---|---:|---:|
| raw | 0.072 | 0.087 |
| graph | 0.683 | 0.807 |
| DVT | 0.877 | 1.434 |

Full aggregate results and source hashes
[here](../benchmarks/dvt_shared_backbone_development_v1_aggregates.json).
Local aggregate SHA256
`cfc20fe12553b12630f43a17a3a60294ff1e148082a10047192e157915898f3a`.
Elapsed script 2.866 s excluding prior downloads; four previously seen
scenes are a development diagnostic, not evidence for another new family
until a new independent protocol passes. No external model assets or
source bundled into the public package.
