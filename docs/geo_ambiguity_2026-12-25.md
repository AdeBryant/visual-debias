# Geometry-aware repeated-part audit — 2026-12-25

## Verified protocol

[Telling Left from Right, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhang_Telling_Left_from_Right_Identifying_Geometry-Aware_Semantic_Correspondence_CVPR_2024_paper.pdf), defines geometry-aware correspondences using visible siblings of semantically similar parts. We use the published [index groups](https://raw.githubusercontent.com/Junyi42/GeoAware-SC/master/utils/utils_geoware.py) SPAIR_GEO_AWARE repeated groups, not their model or code. Original per-image annotations are already inside the validated SPair archive. Opened exactly 250 ImageAnnotation members matching the locked 216 dev pairs; all 1,566 source AND target keypoint IDs/coordinates match original pair JSONs, mirror=0. Bus index offsets follow the released 30-keypoint index format. All 18 category groups verified disjoint. Target group visibility includes siblings visible only in target, as in [published implementation](https://raw.githubusercontent.com/Junyi42/GeoAware-SC/master/pck_train.py#L176-L199). Pair azimuth_gap = min(|source-target|,8-|source-target|), IDs0–7 from image annotation. No pose, group, target point or target box is used to choose predictions; only scoring after unrestricted target-grid argmax. Identical DINOv3, raw/blank output hits reproduced (838/817), rank and energy controls as before, contrast evaluated only on 108 alternative category pairs (778 points, calibration category separated). This is a local dev protocol, not published benchmark PCK.

For ambiguous points, record hit, **sibling-only** (not a PCK hit but within tolerance of any other visible same-group part), separated subgroup all visible siblings >2×threshold away from true point, and separately **labeled candidate oracle**: own nearest target grid token compared against other same-group labeled nearest grid tokens. Strict maximum; if own token duplicates a sibling's token it is unscorable. Oracle is for attribution only and not a deployable candidate restriction. No independent semantic holdout. Factual repeated-group index metadata is a local JSON input (`spair-geo-groups-v1.json` SHA256 `04864fcbb7248bd843e3256bd79160a95cc41fc8664feb302f1a29355205aaa9`), not third-party source distributed in our repo. To reproduce, populate JSON key "groups" with repeated arrays in published SPAIR_GEO_AWARE, evaluating numeric offsets and omitting singletons, preserve author source reference; local file retained.

## Geometry is not simply positional nuisance

| Subset | N | Raw hit | Blank full | Partial equal-energy | Random20 | Random69 |
|---|---:|---:|---:|---:|---:|---:|
| All | 1566 | 838 | 817 | 838 | 827 | 825 |
| Geo-aware | 951 | 428 | 400 | 432 | 424 | 423 |
| Non-geo | 615 | 410 | 417 | 406 | 403 | 402 |
| Geo separated | 612 | 278 | 241 | 278 | 271 | 275 |

951/1566=60.73% geo-aware. Raw geometry-aware micro44.99% vs non-geo66.67%, but these are different points and category/pose mixtures (not causal evidence by themselves). Blank full **hurts** repeated-part matching (68 fixes, 96 harms), increases sibling-only errors 198→230, group-restricted strict oracle drops 545/948→481/948 (57.49→50.74%). Three geo-aware points unscorable because own/sibling grid token duplicate. Partial blank 527/948 oracle, random20 538/948 and random69 542/948: downweighting positional features can discard needed relation information, not just spurious position. On separated geo points loss is stronger 278→241, sibling-only 115→143. Contrast on evaluation-only 443 geo points raw201/443, blank170, contrast-full182, contrast-matched197; on 318 separated points raw149, contrast full130, matched143. No universal deletion win.

## Pose-dependent tradeoff (descriptive subgroup, not a deployable gate)

| Pose gap (8 azimuth bins) | Geo N | Raw correct | Blank full correct | Partial | Random20 | Random69 |
|---|---:|---:|---:|---:|---:|---:|
|0|334|181|170|184|177|174|
|1|328|170|144|169|171|173|
|2|119|39|38|37|37|37|
|3|125|29|35|32|30|30|
|4|45|9|13|10|9|9|

In particular nearby bins 0/1 hurt (−37 hits), large gaps3/4 help (+10/170 =+5.88pp). Non-geo large gaps also improve (+4 and +6 hits). **Descriptive GT pose oracle** (raw for gap<=2, blank full for gap>=3) on all dev points would yield 858/1566 vs raw838 (+1.28pp), not a deployable method; subgroup selected after observing results, shared photos and small high-gap sample, not a confirmatory estimate. The long-gap result is a meaningful conditional signal not obtained by rank/energy-matched shams. At the same time raw is stronger exactly where geometry awareness matters in most ordinary poses. Do not interpret absolute pose as ground truth for bias or map a visible label to an inference input. The appropriate next gate is a **single unsupervised pose-related switch** before claiming failure: compare fixed sign of original-vs-horizontally-flipped source mutual-token affinity (related to published adaptive pose alignment, not novel), with equal-cost vertical flip control and existing raw positional/matched-rank random fallback. Do not use target pose labels, explicit part correspondences, target boxes or labeled keypoint permutation when deciding the switch. Use both global and within-category/photo-sensitive metrics, report proxy discrimination and route fixes/harms. Compare same budget and no threshold sweep. The frozen ground-truth pose gate is only a descriptive upper-context reference, not a theoretical oracle ceiling. If proxy-based selection cannot improve robustly beyond raw/zero-label baselines, close adaptive deletion and prepare a comprehensive transparent stop report; no indefinitely searching subgroups. If robust, require later category/image-disjoint verification and a strong prior-art comparison.

30 unit tests pass; run 17.25s (includes calibration and archive read). Local result SHA256 `48087f3132b7e2d8a657f26d01b384d7a7a3ad65f177600f0649e14309e60728`. No third-party source, image, annotations or weights committed.
