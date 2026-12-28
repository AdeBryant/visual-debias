"""Candidate public torch iterator: real parity and end-to-end fixed B32 workload."""
import sys,time,json
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parent;P11=ROOT.parent/"phase11-scale-v1";P8=ROOT.parent/"phase8-fidelity-v1";P10=ROOT.parent/"phase10-anomalydino-v1"
sys.path.insert(0,str(ROOT/"package"))
from visual_debias import open_feature_array
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision("highest")
assert torch.cuda.is_available()
device="cuda";q=np.load(P11/"queries-real-dev.npy");q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-30);qt=torch.from_numpy(q).to(device)
reference=json.loads((P11/"rss-corrected"/"real-search.json").read_text())
profiles={bits:sorted((P11/"gallery").glob("*/"+bits)) for bits in ("int4","int8")}
def parity(paths,chunk):
    result=dict(stores=0,rows=0,batches=0)
    for path in paths:
        with open_feature_array(path) as r:
            for a,b in zip(r.iter_rows(chunk_rows=chunk),r.iter_torch_rows(device=device,chunk_rows=chunk),strict=True):
                assert np.array_equal(a.coordinates,b.coordinates)
                assert torch.equal(torch.from_numpy(a.values),b.values.cpu())
                result["rows"]+=len(a.values);result["batches"]+=1
        result["stores"]+=1
    return result
regression={}
for key,paths in profiles.items():regression[key]=parity(paths,32768)
regression["sam"]=parity(sorted(p.parent for p in (P8/"production-sam").rglob("raw-feature.json")),4096)
regression["slideflow"]=parity(sorted(p.parent for p in (P8/"production-wsi").rglob("raw-feature.json")),1024)
regression["anomalydino"]=parity(sorted(p.parent for p in (P10/"persist-heldout"/"int4").rglob("raw-feature.json")),4096)
print("PARITY",regression,flush=True)
def bench(bits,direct):
    t0=time.perf_counter();s=np.empty((len(q),0),np.float32);i=np.empty((len(q),0),np.int64);offset=0
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    for p in profiles[bits]:
        with open_feature_array(p) as r:
            batches=(r.iter_torch_rows(device=device,chunk_rows=32768) if direct else r.iter_rows(chunk_rows=32768))
            for b in batches:
                v=b.values if direct else torch.from_numpy(np.ascontiguousarray(b.values)).to(device)
                v=torch.nn.functional.normalize(v,dim=1,eps=1e-30)
                score,ids=torch.topk(qt@v.T,10,dim=1);score=score.cpu().numpy();ids=ids.cpu().numpy()
                ds=np.concatenate((s,score),1);ix=np.concatenate((i,ids+offset),1)
                order=np.stack([np.lexsort((xx,-ss))[:10] for ss,xx in zip(ds,ix)])
                s=np.take_along_axis(ds,order,1);i=np.take_along_axis(ix,order,1);offset+=len(v)
    torch.cuda.synchronize();r=reference[bits+"-resident"]
    return dict(wall_s=time.perf_counter()-t0,rows=offset,same_code_ordered_matches=int(np.sum(np.all(i==np.array(r["ids"]),axis=1))),same_code_set_recall=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(i,r["ids"])])),score_delta=float(np.max(np.abs(s-np.array(r["scores"])))),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
out={bits:{"direct":[],"cpu_decode":[] } for bits in profiles}
for bits in profiles:
    for order in ((False,True),(True,False),(False,True)):
        for direct in order:
            val=bench(bits,direct);out[bits]["direct" if direct else "cpu_decode"].append(val);print(bits,direct,val,flush=True)
(ROOT/"torch-rows-real.json").write_text(json.dumps(dict(regression=regression,benchmark=out),indent=2))

