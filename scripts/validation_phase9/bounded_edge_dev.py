from pathlib import Path
import sys,json,time,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent; P8=ROOT.parent/"phase8-fidelity-v1"; OLD=ROOT.parent/"phase7-microsam-v1"
sys.path.insert(0,str(P8/"package"))
from visual_debias.raw_feature import RawFeatureArray
native=OLD/"slideflow-pilot-level0"/"native"
def get(name):
    p=native/name
    return [np.load(p/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in ["grid","valid","label"]]
def norm(x):
    x=np.asarray(x,dtype=np.float64);d=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,d,out=np.zeros_like(x),where=d>0)
def top(s,k=10,ids=None):
    ids=np.arange(len(s)) if ids is None else ids
    return ids[np.lexsort((ids,-s))[:k]]
def radius(a,b):
    return np.nextafter(np.linalg.norm(a-b,axis=1).astype(np.float32),np.float32(np.inf)).astype(np.float64)+1e-12
def check(a,b,query,k):
    # no production claim, catches ties, zeros and mixed large/small magnitudes
    u=norm(a);r=norm(b);q=norm(query[None])[0];t=u@q;s=r@q;rad=radius(u,r)
    assert np.all(abs(t-s)<=rad)
    ref=top(t,k);th=np.partition(s-rad,-k)[-k];c=np.flatnonzero(s+rad>=th-1e-12)
    assert np.array_equal(top(t[c],k,c),ref)
    seed=top(s,k);th=min(t[seed]);c=np.flatnonzero(s+rad>=th-1e-12)
    assert np.array_equal(top(t[c],k,c),ref)
rng=np.random.default_rng(18);cases=0
for D in (1,7,64,2048):
    for mode in ("duplicate","near","zero","large","tiny"):
        a=rng.normal(size=(50,D)).astype("float32");b=a.copy();q=rng.normal(size=D).astype("float32")
        if mode=="duplicate":a[:15]=a[15];b=a.copy();q=a[15].copy()
        elif mode=="near":a[:20]=a[21];a[:20,0]=np.nextafter(a[:20,0],np.float32(np.inf));b=a.copy();b[:20,0]=a[21,0]
        elif mode=="zero":a[:15]=0;b[10:25]=0
        elif mode=="large":a*=1e35;b=a.copy();b[::2]*=.9;q*=1e35
        elif mode=="tiny":a*=1e-37;b=a.copy();b[::2]=0;q*=1e-37
        for k in (1,10,50):check(a,b,q,k);cases+=1
x,v,l=get("tumor_084");tx,tv,tl=get("tumor_091"); raw=np.memmap(ROOT/"original-dev-fp32.bin",dtype="<f4",mode="r").reshape(-1,2048)
n,d=raw.shape;u=norm(raw);rng=np.random.default_rng(20261228);q=[]
for k in (0,1):
    a=np.argwhere(tv & (tl==k));rng.shuffle(a);q.extend(tx[i,j] for i,j in a[:16])
q=norm(q)
def stat(a):return {"mean":float(np.mean(a)),"p50":float(np.median(a)),"p95":float(np.percentile(a,95))}
out={"edge_cases":cases,"gallery_n":n,"dim":d,"source_sha256":hashlib.sha256(memoryview(raw)).hexdigest(),"variants":{}}
with RawFeatureArray(P8/"production-wsi"/"tumor_084") as f:
    rec=norm(f[:][v]);rad=radius(u,rec)
    for g in (128,512,1024):
        times=[];counts=[]
        for a in q:
            t=time.perf_counter()
            s=np.empty(n,np.float64)
            for start in range(0,n,g):
                end=min(n,start+g);r=norm(f._decode_rows(np.arange(start,end)))
                s[start:end]=r@a
            assert np.allclose(s,rec@a,rtol=0,atol=1e-12)
            seed=top(s);true=u@a;th=min(true[seed]);c=np.flatnonzero(s+rad>=th-1e-12)
            assert np.array_equal(top(true[c],10,c),top(true))
            times.append((time.perf_counter()-t)*1000);counts.append(len(c))
        out["variants"][str(g)]={"coarse_and_certificate_ms":stat(times),"candidate_n":stat(counts),"largest_decoded_float64_block_bytes":g*d*8,"note":"Bounded decode chunk only; NumPy temporary buffers and code mmap residency not included; timings include reference checks, not remote I/O or peak RSS."}
(ROOT/"bounded-edge-dev.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))

