"""Physical 10M repeated/perturbed stress records, not independent imagery."""
from pathlib import Path
import sys,json,time,shutil
import numpy as np,zarr,numcodecs
ROOT=Path(__file__).resolve().parent
P3=ROOT.parent/"feature-codec-phase3-dev-v1";P10=ROOT.parent/"phase10-anomalydino-v1"
sys.path.insert(0,str(P10/"package"))
from visual_debias import write_raw_features,open_feature_array
real=P3/"heldout-S-quality-v1"/"S"/"fp16"
p=json.loads((ROOT/"frozen-real-plan.json").read_text())
r=json.loads((ROOT/"rss-corrected"/"real-search.json").read_text())
assert r["int4-resident"]["original_fp16_R10"]<.8 and r["int8-resident"]["original_fp16_R10"]>=.8
assert r["int8-resident"]["stored_bytes"]<=.75*r["zarr-resident"]["stored_bytes"]
d=384;N=sum(a["rows"] for a in p["gallery"]);target=10_000_000
sources=[np.load(real/a["source"],mmap_mode="r").reshape(-1,d) for a in p["gallery"]]
ends=np.cumsum([len(a) for a in sources]);starts=np.r_[0,ends[:-1]]
stress=ROOT/"stress10m";stress.mkdir(exist_ok=True)
# Reserve at least 15 GB for other work; estimated new archive ~19 GB.
free=shutil.disk_usage(ROOT).free
assert free>=35_000_000_000,f"insufficient free disk for stress: {free}"
meta={"scope":"10,000,000 physically persisted rows derived from cyclic repeats of prior real 1,357,586 vectors with deterministic two-channel FP16 perturbations; not independent real imagery or new accuracy evidence","target_rows":target,"shards":10,"shape_per_shard":[1000,1000,d],"selection":"INT8 passed real systems gate; INT4 failed 0.8 original R10, no further tuning","transform":"base index g % N; first channel +0.0005*(g//N), second channel +0.0002*((g%17)-8), cast FP16","disk_free_start_bytes":free,"chunk_rows":4096}
(ROOT/"frozen-stress-plan.json").write_text(json.dumps(meta,indent=2))
codec=numcodecs.Blosc(cname="zstd",clevel=3,shuffle=numcodecs.Blosc.SHUFFLE)
def size(p):return p.stat().st_size if p.is_file() else sum(q.stat().st_size for q in p.rglob("*") if q.is_file())
out={}
for j in range(10):
    name=f"shard{j:02d}";sub=stress/name;sub.mkdir(exist_ok=False);n=1_000_000
    s=time.perf_counter();a=np.lib.format.open_memmap(sub/"fp16.npy",mode="w+",shape=(1000,1000,d),dtype=np.float16);flat=a.reshape(n,d)
    for st in range(0,n,4096):
        stop=min(n,st+4096);g=np.arange(j*n+st,j*n+stop,dtype=np.int64);ii=g%N
        x=np.empty((len(g),d),dtype=np.float32)
        for k,arr in enumerate(sources):
            keep=(ii>=starts[k])&(ii<ends[k])
            if keep.any():x[keep]=arr[ii[keep]-starts[k]]
        x[:,0]+=(.0005*(g//N)).astype(np.float32)
        x[:,1]+=(.0002*((g%17)-8)).astype(np.float32)
        flat[st:stop]=x.astype(np.float16)
    a.flush();entry={"rows":n,"fp16_npy_bytes":size(sub/"fp16.npy"),"fp16_build_s":time.perf_counter()-s}
    s=time.perf_counter();z=zarr.open_array(str(sub/"fp16.zarr"),mode="w",shape=(n,d),chunks=(4096,d),dtype="float16",zarr_format=2,compressor=codec)
    for st in range(0,n,4096):z[st:min(n,st+4096)]=flat[st:min(n,st+4096)]
    entry.update(fp16_zarr_bytes=size(sub/"fp16.zarr"),fp16_zarr_build_s=time.perf_counter()-s)
    s=time.perf_counter();write_raw_features(sub/"int8",a,bits=8,chunk_rows=4096,metadata={"source":name,"scope":"synthetic repeated/perturbed stress; not new real images"})
    with open_feature_array(sub/"int8") as rr:assert rr.valid_rows==n
    entry.update(int8_bytes=size(sub/"int8"),int8_build_and_verify_s=time.perf_counter()-s)
    del flat,a,z;out[name]=entry;print(name,entry,flush=True)
    (ROOT/"stress-build-partial.json").write_text(json.dumps(out,indent=2))
    assert shutil.disk_usage(ROOT).free>15_000_000_000,"disk reserve violated; stop"
(ROOT/"stress-build.json").write_text(json.dumps(out,indent=2))
print("physical 10M complete",flush=True)
