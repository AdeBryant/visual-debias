"""One-time residency vs repeated suffix reads, end-to-end including fill."""
from __future__ import annotations
import argparse,json,time,tempfile
from pathlib import Path
import numpy as np
from visual_debias import SpatialPQIndex,AdaptiveSearcher
from scripts.benchmark_adaptive_io import _RangeServer,calibrate
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",required=True,type=Path);p.add_argument("--queries",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path);p.add_argument("--delays-ms",nargs="*",type=float,default=[2.,5.])
    p.add_argument("--bandwidth-mb-s",type=float,default=100.)
    a=p.parse_args(argv)
    if a.output.exists():raise FileExistsError(a.output)
    qs=np.load(a.queries,allow_pickle=False);res=[]
    with SpatialPQIndex.open(a.index) as idx,tempfile.TemporaryDirectory() as td:
        probe=Path(td)/"probe";probe.write_bytes(np.random.default_rng(11).bytes(2*1024*1024))
        suffix=idx.path/"suffix.npy";size=suffix.stat().st_size
        # Full original code-space reference; not part of timed batch policies.
        ref=[idx.search(q,mode="full") for q in qs]
        for j,d in enumerate(a.delays_ms):
            with _RangeServer(suffix,probe,d/1000,a.bandwidth_mb_s*1e6) as server:
                profile,cal=calibrate(lambda pos,n:server.read("/probe",pos,n,probe.stat().st_size),probe.stat().st_size)
                engine=AdaptiveSearcher(idx,profile,read_at=lambda pos,n:server.read("/suffix",pos,n,size))
                modes=["never","always","adaptive"];modes=modes[j%3:]+modes[:j%3];rows=[]
                for policy in modes:
                    r=engine.search_batch(qs,cache_policy=policy)
                    fail=sum(not np.array_equal(x.coordinates,y.coordinates) or not np.allclose(x.scores,y.scores,atol=1e-12,rtol=0) for x,y in zip(ref,r.results))
                    rows.append({"cache_policy":policy,"queries":len(qs),"elapsed_seconds":r.elapsed_seconds,
                                 "cache_load_seconds":r.cache_load_seconds,"cache_load_bytes":r.cache_load_bytes,
                                 "cached_after_queries":r.cached_after_queries,"read_bytes":r.read_bytes,
                                 "range_requests":r.range_requests,"disagreements":int(fail)})
                z={"injected_delay_ms":d,"paced_MBps":a.bandwidth_mb_s,"profile":profile.__dict__,"calibration":cal,"rows":rows}
                res.append(z);print(json.dumps(z),flush=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(res,f,indent=2)
    return int(any(x["disagreements"] for r in res for x in r["rows"]))
if __name__=="__main__":raise SystemExit(main())
