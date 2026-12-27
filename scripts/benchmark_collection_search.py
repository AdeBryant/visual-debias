"""Compare exact collection top-k on the same shared-dictionary index."""
from __future__ import annotations
import argparse,json,tempfile,time
from pathlib import Path
import numpy as np
from visual_debias import SpatialPQCollection,CollectionSearcher
from scripts.benchmark_adaptive_io import calibrate

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collection",required=True,type=Path);p.add_argument("--queries",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path);p.add_argument("--k",type=int,default=10)
    p.add_argument("--max-open-scenes",type=int,default=4)
    a=p.parse_args(argv)
    if a.output.exists():raise FileExistsError(a.output)
    qs=np.load(a.queries,allow_pickle=False)
    if qs.ndim!=2 or not len(qs):p.error("queries must be nonempty N×C")
    t=time.perf_counter();coll=SpatialPQCollection.open(a.collection);sizes=[]
    # Full verification before timing. The local archive is trusted immutable
    # during these serial read-only runs; no hash bypass for unverified data.
    for n in sorted(coll.names):
        with coll.open_index(n) as idx:sizes.append({"scene":n,"shape":idx.shape,"geometry_bytes":sum(x.nbytes for x in (idx.order,idx.inverse,idx.block_ids))})
    verify_seconds=time.perf_counter()-t
    trusted=SpatialPQCollection.open(a.collection,verify=False)
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/"probe";f.write_bytes(np.random.default_rng(1).bytes(2*1024*1024))
        with f.open("rb",buffering=0) as g:
            def read_at(pos,n):g.seek(pos);return g.read(n)
            profile,cal=calibrate(read_at,f.stat().st_size)
    methods={"full_independent":("full",False),"certified_independent":("certified",False),
             "certified_global":("certified",True),"adaptive_independent":("adaptive",False),"adaptive_global":("adaptive",True)}
    rows=[];checks=0;fail=0
    with CollectionSearcher(trusted,profile,max_open_scenes=a.max_open_scenes) as engine:
        # Warm any scene handles fitting the configured LRU, report separately.
        t=time.perf_counter()
        for n in trusted.names:engine._index(n)
        warm_open=time.perf_counter()-t
        for j,q in enumerate(qs):
            # Alternate order to temper warm-cache and scheduling effects.
            names=list(methods);names=names[j%len(names):]+names[:j%len(names)];results={}
            for name in names:
                mode,prune=methods[name];t=time.perf_counter();v=engine.search(q,a.k,mode=mode,global_prune=prune);ms=(time.perf_counter()-t)*1000
                results[name]=v;rows.append({"query":j,"method":name,"wall_ms":ms,"bytes":v.read_bytes,"requests":v.range_requests,
                                            "candidates":v.candidate_count,"pruned_scenes":v.scenes_pruned,"routes":v.routes})
            oracle=results["full_independent"]
            for name,v in results.items():
                if name=="full_independent":continue
                checks+=1
                if (v.scenes!=oracle.scenes or not np.array_equal(v.coordinates,oracle.coordinates)
                    or not np.allclose(v.scores,oracle.scores,atol=1e-12,rtol=0)):fail+=1
    summaries={}
    for name in methods:
        v=[r for r in rows if r["method"]==name]
        summaries[name]={"median_ms":float(np.median([r["wall_ms"] for r in v])),"p95_ms":float(np.percentile([r["wall_ms"] for r in v],95)),
                         **{f"mean_{k}":float(np.mean([r[k] for r in v])) for k in ("bytes","requests","candidates","pruned_scenes")}}
    out={"scene_count":len(sizes),"token_count":sum(x["shape"][0]*x["shape"][1] for x in sizes),
         "actual_collection_bytes":coll.storage_bytes,"scenes":sizes,"verify_seconds":verify_seconds,
         "warm_open_seconds":warm_open,"max_open_scenes":a.max_open_scenes,"profile":profile.__dict__,"calibration":cal,
         "queries":len(qs),"exact_checks":checks,"disagreements":fail,"summary":summaries,"rows":rows}
    with a.output.open("x",encoding="utf-8") as f:json.dump(out,f,indent=2)
    print(json.dumps({k:v for k,v in out.items() if k!="rows"},indent=2))
    return int(fail>0)
if __name__=="__main__":raise SystemExit(main())
