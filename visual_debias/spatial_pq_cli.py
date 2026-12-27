"""Command-line spatial feature codec for .npy feature maps."""
import argparse,json
from pathlib import Path
import numpy as np
from .spatial_pq import SpatialPQCodec,SpatialPQIndex
def _save(path,x):
    with Path(path).open("xb") as f:np.save(f,x,allow_pickle=False)
def main(argv=None):
    p=argparse.ArgumentParser(prog="visual-debias-pq",description="Spatial residual PQ index; compressed-domain certified search")
    sub=p.add_subparsers(dest="action",required=True)
    f=sub.add_parser("fit",help="fit train-only residual codebooks")
    f.add_argument("maps",nargs="+");f.add_argument("--output",required=True);f.add_argument("--rank",type=int,required=True)
    f.add_argument("--block-size",type=int,default=16);f.add_argument("--centroids",type=int,default=256)
    f.add_argument("--samples-per-map",type=int,default=6000);f.add_argument("--iterations",type=int,default=16)
    f.add_argument("--seed",type=int,default=0);f.add_argument("--device",default="cpu")
    e=sub.add_parser("encode",help="create a new feature index");e.add_argument("map");e.add_argument("--calibration",required=True);e.add_argument("--output",required=True);e.add_argument("--device",default="cpu");e.add_argument("--batch-rows",type=int,default=8192)
    r=sub.add_parser("roi",help="decode native token bounds");r.add_argument("index");r.add_argument("--bounds",nargs=4,type=int,metavar=("Y0","X0","Y1","X1"),required=True);r.add_argument("--output",required=True)
    s=sub.add_parser("search",help="rank locations by a C-dimensional query");s.add_argument("index");s.add_argument("query");s.add_argument("--k",type=int,default=10);s.add_argument("--mode",choices=("certified","full","approximate","cached","adaptive"),default="certified");s.add_argument("--candidate-budget",type=int,default=512);s.add_argument("--device",default="cpu");s.add_argument("--precision",choices=("float32","float64"),default="float64")
    i=sub.add_parser("inspect",help="verify component integrity and print size");i.add_argument("index")
    for pc in (r,s,i):pc.add_argument("--scene",help="name of scene in shared-dictionary collection")
    z=sub.add_parser("pack",help="deduplicate dictionaries into a collection");z.add_argument("--scene",action="append",required=True,metavar="NAME=INDEX");z.add_argument("--output",required=True)
    zi=sub.add_parser("collection-info",help="verify and inspect a packed collection");zi.add_argument("collection")
    cs=sub.add_parser("collection-search",help="exact top-k across scene collection (CPU)")
    cs.add_argument("collection");cs.add_argument("query");cs.add_argument("--k",type=int,default=10)
    cs.add_argument("--mode",choices=("adaptive","certified","full"),default="adaptive")
    cs.add_argument("--max-open-scenes",type=int,default=4);cs.add_argument("--no-global-prune",action="store_true")
    bs=sub.add_parser("search-batch",help="CPU exact batch with budgeted suffix residency")
    bs.add_argument("index");bs.add_argument("queries");bs.add_argument("--scene")
    bs.add_argument("--k",type=int,default=10);bs.add_argument("--cache-policy",choices=("adaptive","always","never"),default="adaptive")
    for pp in (s,cs,bs):
        pp.add_argument("--request-ms",type=float,default=.01)
        pp.add_argument("--bandwidth-mb-s",type=float,default=500.)
        pp.add_argument("--max-request-mib",type=int,default=8)
        pp.add_argument("--cache-mib",type=int,default=64)
        pp.add_argument("--small-full-kib",type=int,default=64)
    a=p.parse_args(argv)
    def profile():
        from .adaptive_search import IOProfile
        return IOProfile(a.request_ms/1000,a.bandwidth_mb_s*1000000,
                         a.max_request_mib*1048576,a.cache_mib*1048576,a.small_full_kib*1024)
    if a.action=="collection-search":
        from .spatial_pq_collection import SpatialPQCollection
        from .adaptive_search import CollectionSearcher
        coll=SpatialPQCollection.open(a.collection)
        with CollectionSearcher(coll,profile(),max_open_scenes=a.max_open_scenes) as engine:
            z=engine.search(np.load(a.query,allow_pickle=False),a.k,mode=a.mode,global_prune=not a.no_global_prune)
        print(json.dumps({"scenes":z.scenes,"coordinates_yx":z.coordinates.tolist(),"scores":z.scores.tolist(),
            "mode":a.mode,"candidate_count":z.candidate_count,"read_bytes":z.read_bytes,"range_requests":z.range_requests,
            "scenes_pruned":z.scenes_pruned,"query_seconds":z.elapsed_seconds,"routes":z.routes,
            "score_domain":"compressed feature index, not original FP16"}))
        return 0
    if a.action=="search-batch":
        from .adaptive_search import AdaptiveSearcher
        from .spatial_pq_collection import SpatialPQCollection
        context=SpatialPQCollection.open(a.index).open_index(a.scene) if a.scene else SpatialPQIndex.open(a.index)
        with context as idx:
            z=AdaptiveSearcher(idx,profile()).search_batch(np.load(a.queries,allow_pickle=False),a.k,cache_policy=a.cache_policy)
        print(json.dumps({"cache_policy":z.cache_policy,"cached_after_queries":z.cached_after_queries,
             "cache_load_bytes":z.cache_load_bytes,"cache_load_requests":z.cache_load_requests,
             "cache_load_seconds":z.cache_load_seconds,"read_bytes":z.read_bytes,"range_requests":z.range_requests,
             "batch_seconds":z.elapsed_seconds,"results":[{"coordinates_yx":r.coordinates.tolist(),
                 "scores":r.scores.tolist(),"route":r.route} for r in z.results],
             "score_domain":"compressed feature index, not original FP16"}))
        return 0
    if a.action=="fit":
        c=SpatialPQCodec.fit((np.load(q,mmap_mode="r",allow_pickle=False) for q in a.maps),rank=a.rank,block_size=a.block_size,centroids=a.centroids,samples_per_map=a.samples_per_map,iterations=a.iterations,seed=a.seed,device=a.device)
        c.save(a.output);print(json.dumps({"calibration":a.output,"rank":c.basis.shape[1],"groups":c.groups}));return 0
    if a.action=="encode":
        c=SpatialPQCodec.load(a.calibration)
        with c.encode(np.load(a.map,mmap_mode="r",allow_pickle=False),a.output,device=a.device,batch_rows=a.batch_rows) as idx:print(json.dumps({"index":str(idx.path),"shape":idx.shape,"storage_bytes":idx.storage_bytes}))
        return 0
    if a.action in ("pack","collection-info"):
        from .spatial_pq_collection import SpatialPQCollection
        if a.action=="pack":
            items={}
            for pair in a.scene:
                if "=" not in pair:p.error("each --scene must be NAME=INDEX")
                name,path=pair.split("=",1)
                if name in items:p.error("duplicate scene name")
                items[name]=path
            coll=SpatialPQCollection.pack(items,a.output)
        else:coll=SpatialPQCollection.open(a.collection)
        print(json.dumps({"collection":str(coll.path),"scenes":coll.names,"storage_bytes":coll.storage_bytes}));return 0
    if a.scene is not None:
        from .spatial_pq_collection import SpatialPQCollection
        context=SpatialPQCollection.open(a.index).open_index(a.scene)
    else:context=SpatialPQIndex.open(a.index)
    with context as idx:
        if a.action=="inspect":print(json.dumps({"format":idx.manifest["format"],"shape":idx.shape,"block_size":idx.codec.block_size,"groups":idx.codec.groups,"storage_bytes":idx.storage_bytes,"verified":idx.verified},indent=2))
        elif a.action=="roi":_save(a.output,idx.decode_roi(*a.bounds));print(json.dumps({"output":a.output}))
        elif a.action=="search":
            q=np.load(a.query,allow_pickle=False)
            if a.mode=="adaptive":
                if a.device!="cpu":p.error("adaptive mode currently supports CPU only")
                from .adaptive_search import AdaptiveSearcher
                z=AdaptiveSearcher(idx,profile()).search(q,a.k,mode="adaptive")
                print(json.dumps({"coordinates_yx":z.coordinates.tolist(),"scores":z.scores.tolist(),
                    "mode":"adaptive","route":z.route,"candidate_count":z.candidate_count,
                    "read_bytes":z.read_bytes,"range_requests":z.range_requests,"query_seconds":z.elapsed_seconds,
                    "predicted_io_seconds":z.predicted_io_seconds,"score_domain":"compressed feature index, not original FP16"}))
                return 0
            if a.device=="cpu":
                if a.mode=="cached":p.error("cached GPU mode requires --device cuda")
                z=idx.search(q,a.k,mode=a.mode,candidate_budget=a.candidate_budget)
            else:
                from .spatial_pq_torch import TorchSpatialPQSearcher
                with TorchSpatialPQSearcher(idx,device=a.device,precision=a.precision) as searcher:
                    if a.mode=="cached":searcher.cache_suffix()
                    z=searcher.search(q,a.k,mode=a.mode,candidate_budget=a.candidate_budget)
            print(json.dumps({"coordinates_yx":z.coordinates.tolist(),"scores":z.scores.tolist(),"mode":z.mode,"candidate_count":z.candidate_count,"read_bytes":z.read_bytes,"range_requests":z.range_requests,"query_seconds":z.elapsed_seconds,"score_domain":"compressed feature index, not original FP16"}))
    return 0
if __name__=="__main__":raise SystemExit(main())

