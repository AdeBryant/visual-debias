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
