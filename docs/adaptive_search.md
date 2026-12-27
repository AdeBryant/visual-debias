# Resource-aware CPU search and global collection top-k

This experimental extension preserves the v0.3 SpatialPQ index format:
no re-encode, no trained model, no change to original code-space scoring.
It **does not** certify the ranking of the original full-precision features,
nor is it a general ANN or a remote object-store deployment.

## Adaptive suffix range planner

The existing score certificate yields a conservative set of candidate rows.
A physical page can contain one or many candidates, so row count alone is
not a reliable estimate of actual I/O cost. For an explicitly supplied
serial-access profile with per-request fixed cost L and bandwidth B, bridge
a gap of g bytes when g/B ≤ L. Without a span cap, each gap's cost is
independent, so this minimizes additive transfer + request cost for ordered
missing pages; the bounded greedy plan checks the separate contiguous plan
as a fallback. It does not solve parallel request scheduling or predict
CPU/cache effects. A per-query page LRU avoids re-fetching useful pages
between seed scoring and the final candidate read. Request span and retained
page-cache budgets are explicit. The score upper bound is unchanged except
for a more conservative maximum numerical guard.

For small suffixes, or when seed ranges alone are predicted to cost as much
as a complete suffix read, choose full access. Otherwise read the seed and
then use the exact score threshold to choose and merge necessary page
ranges. Whole-suffix fallback is only selected within the configured cache
budget (explicit full reference mode itself can materialize the suffix).
No score approximation is introduced by coalescing: extra read bytes are
never assumed to be additional true candidates. The configured page-cache
budget is not the total process RSS; prefix, scores, candidate arrays and
gather buffers also cost memory.

```python
from visual_debias import SpatialPQIndex, AdaptiveSearcher, IOProfile
profile = IOProfile(request_seconds=0.002, bytes_per_second=100e6)
with SpatialPQIndex.open("scene_index") as idx:
    r = AdaptiveSearcher(idx, profile).search(query, k=10, mode="adaptive")
    print(r.route, r.read_bytes, r.range_requests, r.elapsed_seconds)
```

```bash
visual-debias-pq search scene_index query.npy --mode adaptive --request-ms 2 --bandwidth-mb-s 100
```

The I/O profile is explicit, not an automatic hardware classification.
The benchmark calibrates fixed cost and throughput on an unrelated probe
object (4 KiB and 1 MiB, 9 repeated reads each); the experiment's actual
queries and labels are not used for that calibration. Default profile
values are examples, not performance promises. A read_at callback must
return exact bytes of the verified immutable local suffix from the same
file layout; it is not a complete remote data format, authentication,
authorization, or snapshot verification mechanism. Do not use an untrusted
or mutable mirror. The HTTP test uses a restricted loopback-only Range
server, not real production S3. It measures actual request/transfer execution
with controlled artificial delay and bandwidth pacing. Existing Arrow
[range coalescing](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.read_table.html)
and [S3 Range](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)
are established techniques; we do not claim invention of generic range
coalescing.

## Collection global exact ranking

```python
from visual_debias import SpatialPQCollection, CollectionSearcher, IOProfile
collection = SpatialPQCollection.open("collection")
with CollectionSearcher(collection, IOProfile(), max_open_scenes=3) as engine:
    result = engine.search(query, k=10)
    print(result.scenes, result.coordinates, result.scores)
```
```bash
visual-debias-pq collection-search collection query.npy --k 10 --mode adaptive --max-open-scenes 3
```

A scene's exact scored candidates can establish the global kth threshold.
Subsequent scenes may omit all suffix rows whose conservative compressed
score bound is strictly below that global threshold, including whole scenes
if all rows can be excluded. Exact ties remain eligible; result order is
descending score, ascending scene name, then native raster row/column.
Global search is deterministic relative to the chosen compressed CPU score.
Full independent search is the oracle; `global_prune=False` disables
cross-scene sharing of the threshold. The query is single-threaded and scans scene prefixes (not a graph/ANN index) at
the collection API; separate instances are needed for concurrent callers.
The LRU limits simultaneously open scene handles and metadata, not total OS
page-cache use. Default verified collection reopens validate hashes again;
benchmarks explicitly verify the immutable local collection first and then
use trusted read-only reopens for steady-state timing, never skip
verification of unknown mutable input.

For now only the CPU reference supports adaptive/global search; the optional
Torch GPU per-index backend is unchanged.

## Synthetic development proof (not independent real-image evidence)

Generate two deterministic normalized/prototype-structured synthetic maps:
`python -m scripts.demo_adaptive_io --output dev_io`.
Then run `python -m scripts.benchmark_adaptive_io --index dev_io/large --queries dev_io/large-queries.npy --output dev_io/large-result.json`
(and analogous small map). Fixed six queries per map, three actual query modes,
four conditions; 144 code-space oracle comparisons, no discrepancy.

| 262,144-token synthetic map | Full median ms | Fixed certified median ms | Adaptive median ms |
|---|---:|---:|---:|
| Warm local | 39.77 | 29.37 | 26.35 |
| Loopback +0.5ms | 61.81 | 45.39 | 47.25 |
| Loopback +2ms | 63.79 | 88.64 | 56.24 |
| Loopback +5ms | 80.18 | 160.00 | 68.97 |

At +5ms (100 MB/s pacing), average request count 27.83→1.33 compared
with fixed certified, but mean bytes 0.13→1.97 MB; the smaller request
count wins in this condition. At +0.5ms fixed certified is slightly
faster. +2ms adaptive p95 is worse than full on the six-query trace.
Small-map adaptive chooses full and is essentially the same as full.
These are development examples, not claimed production network or
GPU performance, and no parameters were tuned on the later real maps.
[All synthetic timings, including adverse cases](benchmarks/adaptive-dev-synthetic.json).

## Independent real large-image evaluation

Three full, geographically disjoint new LandCover.ai v1 source images
([public academic dataset](https://landcover.ai.linuxpolska.com/), CC BY-NC-SA
4.0), fixed before reading them, all from previously unused coarse sheet
prefixes; four originally designated training-only sources for calibration.
Pinned authorized public DINOv2-S revision
8c0210022ead0e9012784aecff426ff6613bf835, 448px non-overlap tiles and 14px
native tokens with edge padding removed, normalized FP16. Source images are
~9K, retain all complete native patches. Rank96/block16, 256 centroids,
8 Lloyd iterations, 3000 samples/map. No test data used for calibration,
no tuning of the preceding synthetic prototype on these maps. All query
vectors were selected by a fixed class-stratified seed from the training
source only before gallery indexing, for performance and compressed-ranking
parity (not independent semantic classification). See the
[plan](benchmarks/adaptive-real-plan.json),
[query metadata](benchmarks/adaptive-query-plan.json), and
[complete aggregate and query-level counters](benchmarks/adaptive-real-v1.json).
No external image, weight, feature or fitted codebook is bundled.

| Full valid native feature extent | Shape H×W×C | FP16 NPY bytes |
|---|---:|---:|
| M-34-56-A-b-1-4 | 684×655×384 | 344,079,488 |
| M-34-6-A-d-2-2 | 676×629×384 | 326,556,800 |
| N-33-139-D-c-1-3 | 693×645×384 | 343,284,608 |

Total **1,320,209 actual tokens**, 1,013,920,896 B raw NPY, 78,243,716 B
packed shared-dictionary files (12.96× actual compression), including
all manifests and one dictionary. Same-index independent full vs global
certificate comparisons, 20 fixed query vectors, CPU and warm local files,
three scene handles open simultaneously. First full verification (0.165s) and warm handle opening (0.131s) measured
separately; query policies share the same already verified immutable archive.
All 80 ordered global top-k comparisons against independently full-scored
scene results matched, including scene names, coordinate order and the
specified float64 score tolerance.

| Exact collection policy | Median wall ms | Mean suffix API bytes | Mean range requests | Mean final candidate rows |
|---|---:|---:|---:|---:|
| Full per scene + merge | 495.84 | 31,685,016 | 6.0 | 1,320,209 |
| Certified independently per scene + merge | 323.14 | 2,130,739 | 343.7 | 2,532 |
| Certified with global threshold | 319.67 | 1,633,280 | 265.3 | 1,936 |
| Adaptive independently per scene + merge | 323.02 | 2,894,234 | 234.7 | 2,532 |
| **Adaptive with global threshold** | **313.49** | **2,185,216** | **184.95** | **1,936** |

Global-threshold adaptive is 36.8% faster and requests 93.1% fewer suffix
API bytes than this full independent exact reference; vs the much stronger
independent certified baseline, wall median improves about 3% only and
transferred bytes are slightly greater. Global-threshold certified decreases
the bytes by about 23.3% vs independent certified. The adaptive scheduler
explicitly trades more sequential bytes for fewer requests in the local
profile. Median adaptive-global latency is only ~1.9% below global-certified,
and its p95 is worse; no claim of significant universal speedup. Mean 0.2
whole scenes pruned per query. All scene **prefixes** are scanned, so this
is not sublinear billion-vector ANN. Timing is CPU serial local, not
multi-client concurrency or a GPU performance claim.

A five-query sensitivity run with one open scene handle (max_open_scenes=1)
also agreed in all 20 exact comparisons. The largest live full-scene
geometry tables are 10.75 MB instead of 31.69 MB when all three are open.
These are exact table allocations, not measured peak RAM. The five-query
subset and separate run do not support a direct time comparison with the
20-query three-handle run; actual per-mode timing is retained in the JSON.

### Loopback HTTP access with controlled network cost

First new real index above, five pre-fixed train-source queries (one per
available label), identical suffix file and CPU numerical score. A real
HTTP Range loopback transport with independently measured probe profile
and explicit injected per-request delays and 100 MB/s pacing. Main runs
use an 8 MiB request cap for all modes; the ~10.75 MB full suffix therefore
needs two requests. This is a controlled emulation on real bytes, not
an authenticated remote store or a production network measurement.

| Condition | Full median ms | Fixed certified ms | Adaptive ms | Mean requests fixed→adaptive |
|---|---:|---:|---:|---:|
| Warm local | 152.79 | 85.58 | 91.14 | 135.6→93.6 |
| +0.5 ms | 287.11 | 203.33 | 154.16 | 135.6→41.0 |
| +2 ms | 287.62 | 432.32 | 237.29 | 135.6→22.6 |
| +5 ms | 290.45 | 865.58 | 245.22 | 135.6→9.8 |

Adaptive is slower than certified in the warm local run; it is faster than
the faster of the two fixed methods in the three injected latency conditions.
At +2ms it transfers ~5.02 MB instead of ~0.98 MB (fixed certified) or
~10.75 MB (full), balancing bytes and request overhead. All 60 comparisons
against the original full compressed index agreed. Small sample, no
statistical or cross-platform network generalization claim.

Sensitivity check with a **16 MiB cap** (full now fits one request), same
five queries and no policy adjustment: +2ms full/certified/adaptive
261.56/410.41/221.18ms, +5ms 266.24/888.53/246.46ms. The adaptive advantage
over the faster fixed method remains ~15.4% and ~7.4%, respectively.
Warm local sensitivity results vary slightly across runs; all 45 score
comparisons agreed. This demonstrates the benefit is not solely due to
splitting the full control request in the 8 MiB configuration.

## Batch cache admission (same score domain)

```python
with SpatialPQIndex.open("scene_index") as idx:
    engine = AdaptiveSearcher(idx, profile)
    batch = engine.search_batch(query_matrix, k=10, cache_policy="adaptive")
    print(batch.cached_after_queries, batch.read_bytes, batch.elapsed_seconds)
```
```bash
visual-debias-pq search-batch scene_index queries.npy --cache-policy adaptive --request-ms 2 --bandwidth-mb-s 100
```

The batch policy uses only earlier queries' predicted cost, remaining
query count, and known cost to read the whole suffix. It admits a
whole-suffix in-memory cache within the explicit budget when the remaining
predicted repeated I/O cost exceeds 1.25× the one-time cache fill cost
(at least two queries remaining). Exact resident search still uses the
same certificate, now directly indexing resident code arrays. Cache is
batch-scoped, not persistent across batches, and one-time load is fully
charged. Options always and never are independent fixed controls. The
admission rule is a heuristic, not optimal for all workload distributions.

Same independent new real index, 20 pre-fixed queries, same controlled
HTTP transport and 8 MiB cap; all batch times include actual cache fill:

| Delay | Never cache: total s | Always cache: total s | Adaptive cache: total s | Adaptive cache fill after |
|---|---:|---:|---:|---:|
| +2 ms | 4.273 | 1.797 | 2.053 | 1 query |
| +5 ms | 5.307 | 1.680 | 1.841 | 1 query |

Adaptive admission reduces end-to-end time by 52.0% and 65.3% vs repeated
adaptive suffix reads without residency; always-cache is faster for this
known long batch. Aggregate bytes never→adaptive: 99.57→21.21 MB and
159.15→21.28 MB; always-cache pays only a 10.75 MB initial fill. All 120
comparisons agree with the full compressed index. The policy does not
magically beat the optimal fixed strategy for a known workload; its
value is selecting a strategy with explicit transfer and memory trade-offs
when the query sequence is not known in advance.
