"""GPU streaming comparison using fixed real workload; no product code changes."""
from pathlib import Path
import sys,time,json
import numpy as np,psutil
ROOT=Path(__file__).resolve().parent;P11=ROOT.parent/"phase11-scale-v1";P10=ROOT.parent/"phase10-anomalydino-v1";P3=ROOT.parent/"feature-codec-phase3-dev-v1"
sys.path[:0]=[str(P10/"deps"),str(P10/"package")]
import zarr,torch
from visual_debias import open_feature_array
from visual_debias.raw_feature import _decode
torch.set_num_threads(4)
assert torch.cuda.is_available()
torch.backends.cuda.matmul.allow_tf32=False
torch.set_float32_matmul_precision("highest")
device=torch.device("cuda")
q=np.ascontiguousarray(np.load(P11/"queries-real-dev.npy"),dtype=np.float32);q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-30)
qt=torch.from_numpy(q).to(device)
plan=json.loads((P11/"frozen-real-plan.json").read_text())
reference=json.loads((P11/"rss-corrected"/"real-search.json").read_text())
chunk=32768;d=384
def transfer(a):return torch.from_numpy(np.array(a,copy=True,order="C")).to(device)
def measure(mode):
    torch.cuda.reset_peak_memory_stats();total=0
    sums={k:0. for k in ("open","transfer_decode_normalize","score_topk","merge","close")}
    s=np.empty((len(q),0),np.float32);i=np.empty((len(q),0),np.int64)
    torch.cuda.synchronize();t0=time.perf_counter()
    for scene in plan["gallery"]:
        base=P11/"gallery"/Path(scene["source"]).stem;n=scene["rows"]
        t=time.perf_counter()
        if mode in ("gpu-int8","gpu-decoded-int8"):a=open_feature_array(base/"int8")
        elif mode=="gpu-npy":a=np.load(P3/"heldout-S-quality-v1"/"S"/"fp16"/scene["source"],mmap_mode="r").reshape(-1,d)
        elif mode=="gpu-zarr":a=zarr.open_array(str(base/"fp16.zarr"),mode="r")
        sums["open"]+=time.perf_counter()-t
        for st in range(0,n,chunk):
            end=min(st+chunk,n);t=time.perf_counter()
            if mode=="gpu-int8":
                c=transfer(a._a["codes"][st:end]);lo=transfer(a._a["offset"][st:end]);step=transfer(a._a["scale"][st:end])
                # Separate multiply/add to match stored-reconstruction arithmetic.
                v=(c.float()*step.float()[...,None]+lo.float()[...,None]).reshape(-1,d)
            elif mode=="gpu-decoded-int8":
                v=transfer(_decode(a._a["codes"][st:end],a._a["offset"][st:end],a._a["scale"][st:end],8,d))
            else:v=transfer(a[st:end]).float()
            v=torch.nn.functional.normalize(v,dim=1,eps=1e-30)
            torch.cuda.synchronize();sums["transfer_decode_normalize"]+=time.perf_counter()-t
            t=time.perf_counter()
            score,ii=torch.topk(qt@v.T,10,dim=1,largest=True,sorted=True)
            score=score.cpu().numpy();ii=ii.cpu().numpy();sums["score_topk"]+=time.perf_counter()-t
            t=time.perf_counter();ds=np.concatenate((s,score),1);ix=np.concatenate((i,ii+total),1)
            order=np.stack([np.lexsort((ids,-scores))[:10] for scores,ids in zip(ds,ix)])
            s=np.take_along_axis(ds,order,1);i=np.take_along_axis(ix,order,1);total+=len(v);sums["merge"]+=time.perf_counter()-t
        t=time.perf_counter()
        if mode in ("gpu-int8","gpu-decoded-int8"):a.close()
        else:del a
        sums["close"]+=time.perf_counter()-t
    torch.cuda.synchronize();wall=time.perf_counter()-t0
    ref=reference["int8-resident" if mode in ("gpu-int8","gpu-decoded-int8") else "npy-resident"]
    refi=np.array(ref["ids"]);refs=np.array(ref["scores"])
    return dict(wall_s=wall,stages_s=sums,rows=total,same_code_ordered_matches=int(np.sum(np.all(i==refi,axis=1))),same_code_set_recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(i,refi)])),rank_score_max_abs_delta=float(np.max(np.abs(s-refs))),gpu_torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
modes=["gpu-npy","gpu-zarr","gpu-decoded-int8","gpu-int8"];out={k:[] for k in modes}
# Modest fixed workload; one small warmup not included.
torch.ones((32,384),device=device)@torch.ones((384,64),device=device);torch.cuda.synchronize()
for sequence in (modes,list(reversed(modes)),modes):
    for mode in sequence:
        a=measure(mode);out[mode].append(a);print(mode,a,flush=True)
(ROOT/"profile-gpu.json").write_text(json.dumps(dict(device=torch.cuda.get_device_name(),torch=torch.__version__,results=out),indent=2))

