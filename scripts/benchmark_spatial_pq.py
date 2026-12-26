"""Reproducible query benchmark on user-supplied feature arrays.
No model weights or dataset downloads. Timings include actual query execution
after verified index open; warm local file API, not physical SSD/network I/O.
"""
import argparse,json
from pathlib import Path
import numpy as np
from visual_debias.spatial_pq import SpatialPQIndex

def overlap(a,b):
    return len(set(map(tuple,a))&set(map(tuple,b)))/len(b)
def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("--index",required=True);p.add_argument("--queries",required=True)
    p.add_argument("--output",required=True);p.add_argument("--k",type=int,default=10);p.add_argument("--device",default="cpu");p.add_argument("--precision",choices=("float32","float64"),default="float64")
    p.add_argument("--reference",help="optional original H x W x C feature array for neighbor recall")
    p.add_argument("--gallery-labels");p.add_argument("--query-labels");a=p.parse_args(argv)
    qs=np.load(a.queries,allow_pickle=False)
    if qs.ndim!=2 or not len(qs):raise ValueError("queries must be N x C")
    if bool(a.gallery_labels)!=bool(a.query_labels):raise ValueError("supply both label arrays or neither")
    with SpatialPQIndex.open(a.index) as idx:
        if qs.shape[1]!=idx.shape[2]:raise ValueError("query dimension mismatch")
        g=None if not a.gallery_labels else np.load(a.gallery_labels,allow_pickle=False)
        y=None if not a.query_labels else np.load(a.query_labels,allow_pickle=False)
        if g is not None and (g.shape!=idx.shape[:2] or y.shape!=(len(qs),)):raise ValueError("label shape mismatch")
        raw=None
        if a.reference:
            raw=np.load(a.reference,mmap_mode="r",allow_pickle=False)
            if raw.shape!=idx.shape:raise ValueError("reference shape mismatch")
            # Chunked raw reference search, no full feature reconstruction/cache.
            r=raw.reshape(-1,raw.shape[-1])
        if a.device=="cpu":
            from contextlib import nullcontext
            svc=nullcontext(idx)
        else:
            from visual_debias.spatial_pq_torch import TorchSpatialPQSearcher
            svc=TorchSpatialPQSearcher(idx,device=a.device,precision=a.precision)
        rows={m:[] for m in ("full","certified","approximate")}
        with svc as searcher:
            modes=list(rows)
            for m in modes:searcher.search(qs[0],a.k,mode=m,candidate_budget=max(a.k,512))
            for j,q in enumerate(qs):
                result={}
                for m in modes[j%len(modes):]+modes[:j%len(modes)]:result[m]=searcher.search(q,a.k,mode=m,candidate_budget=max(a.k,512))
                gold=result["full"].coordinates
                if raw is not None:
                    qq=q.astype(np.float64);qq/=np.linalg.norm(qq);best=np.empty(0);bestid=np.empty(0,np.int64)
                    for st in range(0,len(r),8192):
                        z=r[st:st+8192].astype(np.float64);z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
                        score=z@qq;ii=np.arange(st,st+len(score));cat=np.r_[best,score];ids=np.r_[bestid,ii];t=np.lexsort((ids,-cat))[:a.k];best,bestid=cat[t],ids[t]
                    goldraw=np.stack([bestid//idx.shape[1],bestid%idx.shape[1]],-1)
                for m,v in result.items():
                    rec={"ms":v.elapsed_seconds*1000,"read_bytes":v.read_bytes,"requests":v.range_requests,"candidate_count":v.candidate_count,"compressed_topk_recall":overlap(v.coordinates,gold)}
                    if raw is not None:rec["original_neighbor_recall"]=overlap(v.coordinates,goldraw)
                    if g is not None:rec["semantic_precision"]=float((g[v.coordinates[:,0],v.coordinates[:,1]]==y[j]).mean())
                    rows[m].append(rec)
            if a.device!="cpu":
                searcher.cache_suffix();rows["cached"]=[]
                for j,q in enumerate(qs):
                    v=searcher.search(q,a.k,mode="cached");r=searcher.search(q,a.k,mode="full")
                    rows["cached"].append({"ms":v.elapsed_seconds*1000,"read_bytes":0,"requests":0,"candidate_count":v.candidate_count,"compressed_topk_recall":overlap(v.coordinates,r.coordinates)})
        summary={}
        for m,rs in rows.items():
            summary[m]={"median_ms":float(np.median([v["ms"] for v in rs])),"p95_ms":float(np.quantile([v["ms"] for v in rs],.95)),
                "median_read_bytes":float(np.median([v["read_bytes"] for v in rs])),"mean_topk_recall_compressed":float(np.mean([v["compressed_topk_recall"] for v in rs]))}
            if "original_neighbor_recall" in rs[0]:summary[m]["original_neighbor_recall"]=float(np.mean([v["original_neighbor_recall"] for v in rs]))
            if "semantic_precision" in rs[0]:summary[m]["macro_semantic_precision"]=float(np.mean([np.mean([v["semantic_precision"] for j,v in enumerate(rs) if y[j]==k]) for k in np.unique(y)]))
        report={"scope":"warm local file API; score guarantee compressed-domain only; timings exclude loading model/query encoder and index initialization","shape":idx.shape,"index_bytes":idx.storage_bytes,"query_count":len(qs),"k":a.k,"device":a.device,"summary":summary,"runs":rows}
    with Path(a.output).open("x",encoding="utf-8") as f:json.dump(report,f,indent=2)
    print(json.dumps(summary,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())

