from pathlib import Path
import sys,json,time,hashlib
import numpy as np,zarr,numcodecs
ROOT=Path(__file__).resolve().parent
P3=ROOT.parent/"feature-codec-phase3-dev-v1";P10=ROOT.parent/"phase10-anomalydino-v1"
sys.path.insert(0,str(P10/"package"))
from visual_debias import write_raw_features,open_feature_array
real=P3/"heldout-S-quality-v1"/"S"/"fp16";dev=P3/"small-backbone-reference"
paths=sorted(real.glob("*.npy"));assert len(paths)==4
dev_paths=sorted(p for p in dev.glob("*.npy") if "-labels" not in p.name and p.name.startswith("N-"))
assert len(dev_paths)==2
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()
def size(p):return p.stat().st_size if p.is_file() else sum(q.stat().st_size for q in p.rglob("*") if q.is_file())
rng=np.random.default_rng(20261228);q=[];q_meta=[]
for p in dev_paths:
    a=np.load(p,mmap_mode="r");flat=a.reshape(-1,a.shape[-1]);ids=np.sort(rng.choice(len(flat),16,replace=False))
    q.append(np.asarray(flat[ids],dtype=np.float32));q_meta.append({"source":p.name,"sha256":sha(p),"rows":ids.tolist()})
queries=np.concatenate(q);np.save(ROOT/"queries-real-dev.npy",queries)
plan={"phase":"real scale: prior four independently extracted DINOv3-S Phase3 maps, not new holdout","queries":q_meta,"queries_n":len(queries),"gallery":[],"metric":"cosine via float32 Faiss normalization then IndexFlatIP, compare exact in same stored representation separate from original FP16 ranking","formats":["original FP16 NPY","same FP16 Zarr Blosc zstd shuffle 4096-row chunks","RawFeatureArray INT4","RawFeatureArray INT8"],"gate":">=25% actual bank byte reduction vs FP16 Zarr and original FP16 R10 >=.80 on fixed 32 query vectors; exact same-code rankings under stable ID/tie convention. If INT4 fails, choose INT8 only if it passes. Separate scan, ingestion and resident Faiss costs; no test-accuracy claim."}
for p in paths:
    a=np.load(p,mmap_mode="r");assert a.ndim==3 and a.shape[-1]==384 and a.dtype==np.float16
    plan["gallery"].append({"source":p.name,"sha256":sha(p),"shape":list(a.shape),"rows":a.shape[0]*a.shape[1],"npy_bytes":p.stat().st_size})
(ROOT/"frozen-real-plan.json").write_text(json.dumps(plan,indent=2));print("FROZEN",sum(x["rows"] for x in plan["gallery"]),flush=True)
codec=numcodecs.Blosc(cname="zstd",clevel=3,shuffle=numcodecs.Blosc.SHUFFLE)
out={}
for p in paths:
    a=np.load(p,mmap_mode="r");n=a.shape[0]*a.shape[1];name=p.stem;sub=ROOT/"gallery"/name;sub.mkdir(parents=True,exist_ok=True)
    entry={"shape":list(a.shape),"rows":n,"fp16_npy":size(p),"variants":{}}
    zpath=sub/"fp16.zarr"
    if not zpath.exists():
        s=time.perf_counter();z=zarr.open_array(str(zpath),mode="w",shape=(n,384),chunks=(4096,384),dtype="float16",zarr_format=2,compressor=codec)
        flat=a.reshape(-1,384)
        for start in range(0,n,4096):z[start:min(n,start+4096)]=flat[start:min(n,start+4096)]
        entry["variants"]["fp16_zarr"]={"bytes":size(zpath),"build_s":time.perf_counter()-s}
    else:entry["variants"]["fp16_zarr"]={"bytes":size(zpath),"build_s":None}
    for bits in (4,8):
        dst=sub/f"int{bits}"
        s=time.perf_counter()
        if not dst.exists():write_raw_features(dst,a,bits=bits,chunk_rows=4096,metadata={"source":name,"source_dtype":"float16","representation":"normalized DINOv3-S as stored in original Phase3 cache; raw codec retains reconstructed values"})
        with open_feature_array(dst) as r:assert r.shape==a.shape and r.valid_rows==n
        entry["variants"][f"int{bits}"]={"bytes":size(dst),"build_and_verify_s":time.perf_counter()-s}
    out[name]=entry;print("BUILT",name,entry,flush=True)
    (ROOT/"real-build-partial.json").write_text(json.dumps(out,indent=2))
(ROOT/"real-build.json").write_text(json.dumps(out,indent=2))
print("DONE",flush=True)
