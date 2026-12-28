from pathlib import Path
import sys, json, time, os
import numpy as np
ROOT=Path(__file__).resolve().parent
P8=ROOT.parent/"phase8-fidelity-v1"; OLD=ROOT.parent/"phase7-microsam-v1"
sys.path.insert(0,str(P8/"package"))
from visual_debias.raw_feature import RawFeatureArray
native=OLD/"slideflow-pilot-level0"/"native"
def read_scene(name):
    d=native/name
    return [np.load(d/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in ["grid","valid","label"]]
x,v,l=read_scene("tumor_084"); tx,tv,tl=read_scene("tumor_091")
rng=np.random.default_rng(20261228)
q=[]
for k in (0,1):
    a=np.argwhere(tv & (tl==k));rng.shuffle(a)
    q.extend(tx[i,j] for i,j in a[:16])
def norm(x):
    x=np.asarray(x,dtype=np.float64);d=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,d,out=np.zeros_like(x),where=d>0)
raw=np.ascontiguousarray(x[v],dtype="<f4")
q=norm(np.array(q));true_u=norm(raw)
with RawFeatureArray(P8/"production-wsi"/"tumor_084") as f:
    rec=norm(f[:][v])
rad=np.nextafter(np.linalg.norm(true_u-rec,axis=1).astype(np.float32),np.float32(np.inf)).astype(np.float64)+1e-12
n,dim=raw.shape; rowbytes=dim*4
archive=ROOT/"original-dev-fp32.bin"
raw.tofile(archive)
def top(s,k=10):return np.lexsort((np.arange(len(s)),-s))[:k]
def ranges(ids,g):
    p=np.unique(np.asarray(ids)//g)
    if len(p)==0:return []
    splits=np.split(p,np.where(np.diff(p)>1)[0]+1)
    return [(int(s[0]*g),min(n,int((s[-1]+1)*g))) for s in splits]
def access(ids,g,fh):
    ri=ranges(ids,g); d=[];count=0
    for a,b in ri:
        fh.seek(a*rowbytes);buf=fh.read((b-a)*rowbytes)
        assert len(buf)==(b-a)*rowbytes
        count+=len(buf)
        d.append((a,np.frombuffer(buf,dtype="<f4").reshape(b-a,dim)))
    if not len(ids):return np.empty((0,dim)),0,0
    out=np.empty((len(ids),dim),dtype=np.float32)
    for a,z in d:
        ok=(ids>=a)&(ids<a+len(z));out[ok]=z[ids[ok]-a]
    return out,count,len(ri)
records=[]
with archive.open("rb",buffering=0) as f:
    for i,a in enumerate(q):
        s=rec@a; truth=true_u@a; best=top(truth)
        seed=top(s);low=s-rad; upper=s+rad
        th1=float(np.partition(low,-10)[-10]);c1=np.flatnonzero(upper>=th1-1e-12)
        th2=float(min(truth[seed]));c2=np.flatnonzero(upper>=th2-1e-12)
        row={"query":i,"one_wave_n":len(c1),"two_wave_n":len(np.union1d(seed,c2)),"top20_r10":len(set(top(s,20))&set(best))/10,"page":{}}
        for g in (1,4,16,64):
            t=time.perf_counter();z,b1,r1=access(c1,g,f);ret=c1[np.lexsort((c1,-(norm(z)@a)))[:10]];t1=time.perf_counter()-t
            assert np.array_equal(ret,best)
            t=time.perf_counter();z,b2,r2=access(seed,g,f);th=float(min(norm(z)@a));cand=np.flatnonzero(upper>=th-1e-12);z,b3,r3=access(cand,g,f);ret=cand[np.lexsort((cand,-(norm(z)@a)))[:10]];t2=time.perf_counter()-t
            assert np.array_equal(ret,best)
            row["page"][str(g)]={"one_bytes":b1,"one_requests":r1,"one_ms":t1*1000,"two_bytes":b2+b3,"two_requests":r2+r3,"two_ms":t2*1000}
        t=time.perf_counter();f.seek(0);z=f.read();ss=norm(np.frombuffer(z,dtype="<f4").reshape(n,dim))@a;assert np.array_equal(top(ss),best)
        row["full_ms"]=(time.perf_counter()-t)*1000;records.append(row)
def summary(p):return {"mean":float(np.mean(p)),"p50":float(np.median(p)),"p95":float(np.percentile(p,95))}
out={"dev_only":True,"gallery_n":n,"dim":dim,"archive_bytes":archive.stat().st_size,"index_bytes":sum(p.stat().st_size for p in (P8/"production-wsi"/"tumor_084").rglob("*") if p.is_file())+4*n,"queries":len(records),"one_candidates":summary([r["one_wave_n"] for r in records]),"two_candidates":summary([r["two_wave_n"] for r in records]),"full_ms":summary([r["full_ms"] for r in records]),"page":{str(g):{key:summary([r["page"][str(g)][key] for r in records]) for key in ["one_bytes","one_requests","one_ms","two_bytes","two_requests","two_ms"]} for g in (1,4,16,64)},"exact_verified_all_queries":True,"note":"Actual file seek/read byte counts on a compact raw FP32 archive and warm OS cache. Two-wave prototype deliberately charges duplicate reads; no physical disk, network, or strongest-baseline latency claim. Timings exclude coarse score compute, index opening and bounds; further end-to-end comparison required.","records":records}
(ROOT/"page-dev.json").write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!="records"},indent=2))

