# Complementary DIV2K cross-backbone replication — 2026-12-25

[Locked protocol](cross_backbone_replication_protocol_v1.md) was committed
as `fd0e43d9ab01cad8fc1f3f84bf93a6dd09d987c1` before acquisition of new
images. Both runs completed once on the existing RTX 4080 SUPER in float32
(TF32 off). Verified all ten image SHA-256 values against both result files;
no overlap in IDs with the previous natural-image subset. No target fitting.
All ten were feasible, 12 orientations and 3,072 directed queries per
model/shift. Both model sizes use separately estimated aerial fields,
not the same field across models. See [aggregate results and source hashes](../benchmarks/div2k_cross_backbone_v1_aggregates.json).

**Primary S45 passes the frozen gate**: +2.676 pp versus equal-RMS
position mean, eight wins, one tie, one loss; +3.750 pp versus blank,
10/10 images. Descriptive image bootstrap (10,000 resamples of ten images,
seed 20261225; post-hoc uncertainty summary) yields +0.53 to +5.04 pp
versus matched mean.

### Exact patch retrieval, scene-macro %

| Encoder | Shift / overlap (tokens) | Raw | Blank rank20 | Matched mean | Graph | Graph − mean | Wins / 10 |
|---|---|---:|---:|---:|---:|---:|---:|
| S/16 | 45 / 3 **primary** | 27.46 | 47.99 | 49.06 | **51.74** | +2.68 | 8 |
| B/16 | 45 / 3 | 16.89 | 48.32 | 53.13 | **54.45** | +1.33 | 5 |
| S/16 | 40 / 8 | 30.55 | **60.96** | 57.03 | 55.70 | −1.33 | 3 |
| B/16 | 40 / 8 | 22.83 | **66.17** | 63.81 | 63.61 | −0.20 | 6 |

### Within one token, scene-macro %

| Encoder | Shift | Raw | Blank | Matched mean | Graph |
|---|---:|---:|---:|---:|---:|
| S/16 | 45 | 38.05 | 64.08 | 65.23 | 68.55 |
| B/16 | 45 | 21.74 | 61.46 | 67.66 | 69.41 |
| S/16 | 40 | 40.18 | 76.68 | 72.64 | 71.97 |
| B/16 | 40 | 27.30 | 79.02 | 76.50 | 76.07 |

### Mean cosine drift, true and displaced-by-four-patches controls

| Encoder / shift | Raw true / wrong | Blank true / wrong | Mean true / wrong | Graph true / wrong |
|---|---:|---:|---:|---:|
| S45 | .21283 / .33091 | .12296 / .23913 | .14988 / .27555 | .14251 / .26963 |
| B45 | .27900 / .39712 | .13074 / .26036 | .15159 / .28001 | .14355 / .27294 |
| S40 | .19297 / .32154 | .09813 / .22484 | .12186 / .25738 | .11691 / .25434 |
| B40 | .25087 / .38081 | .10287 / .24434 | .13208 / .27220 | .12541 / .26702 |

**Boundary matters.** B45 is directionally positive but smaller; secondary
40-token shifts are both worse than blank, and slightly below matched mean.
The smaller drift from blank does not uniquely predict retrieval performance.
Overlap width is associated with a ranking reversal here, not proof of a
causal mechanism or a validated automatic selector. Retain the narrower
3-token-overlap retrieval claim for two DINOv3 sizes; don't claim robustness
to all shifts, new model families, semantic matching, known-origin segmentation,
or blind registration. Do not tune on these complementary images. Separate
future protocols should compare width-specific strategies and competing controls
using new data, for real use cases where relative tile positions are unknown
to the retrieval operation and embeddings are the available representation.

Reproduction from source checkout (local authorized data and checkpoint
paths; replace placeholders; never redistribute imagery or weights):
```bash
python -m scripts.download_div2k_subset --output new_div2k --ids 0806 0816 0826 0836 0846 0856 0866 0876 0886 0896
python -m scripts.probe_cross_backbone_replication --model small --aerial /data/aerial --aerial-prior /results/tile-confirmatory-test-v1.json --natural new_div2k --weights /models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth --dinov3-repo /source/dinov3 --output small-result.json
python -m scripts.probe_cross_backbone_replication --model base --aerial /data/aerial --aerial-prior /results/tile-confirmatory-test-v1.json --natural new_div2k --weights /models/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth --dinov3-repo /source/dinov3 --output base-result.json
```
Field RMS: S .34218879, B .40916212, matches previous B field. Local result
files SHA-256 S `510b8bbf096823696771109eae7ad3bf46930e271659b7327506e36f7cea684d`,
B `9023290dd19eb81975253cb0c45df23b44ba2c3a98ec4ea244538946eeb30847`.
Elapsed S 8.253 s / B 14.196 s excluding dataset acquisition, not an
end-to-end performance comparison.
