"""Faiss SQ8 vector-only native archive control; not a spatial array."""
from pathlib import Path
import sys,json,time,subprocess,argparse
import numpy as np,psutil
ROOT=Path(__file__).resolve().parent
P3=ROOT.parent/"feature-codec-phase3-dev-v1";P10=ROOT.parent/"phase10-anomalydino-v1"
sys.path[:0]=[str(P10/"deps"),str(P10/"package")]
import faiss
faiss.omp_set_num_threads(4)
plan=json.loads((ROOT/"frozen-real-plan.json").read_text());d=384
archive=ROOT/"faiss-sq8.index"
norm=lambda x: np.array(x,dtype=np.float32,order="C",copy=True)
def normalize(a):
    a=norm(a);faiss.normalize_L2(a);return a
def build():
    rng=np.random.default_rng(20261228);samples=[]
    for source in plan["queries"]:
        a=np.load(P3/"small-backbone-reference"/source["source"],mmap_mode="r").reshape(-1,d)
        candidates=np.setdiff1d(np.arange(len(a)),source["rows"])
        chosen=rng.choice(candidates,16384,replace=False)
        samples.append(normalize(a[chosen]))
    x=np.concatenate(samples)
    idx=faiss.IndexScalarQuantizer(d,faiss.ScalarQuantizer.QT_8bit,faiss.METRIC_INNER_PRODUCT)
    t=time.perf_counter();idx.train(x);train_s=time.perf_counter()-t
    t=time.perf_counter()
    for source in plan["gallery"]:
        a=np.load(P3/"heldout-S-quality-v1"/"S"/"fp16"/source["source"],mmap_mode="r").reshape(-1,d)
        for j in range(0,len(a),4096):idx.add(normalize(a[j:j+4096]))
    add_s=time.perf_counter()-t;t=time.perf_counter();faiss.write_index(idx,str(archive));write_s=time.perf_counter()-t
    (ROOT/"faiss-sq8-build.json").write_text(json.dumps(dict(rows=idx.ntotal,dim=d,train_n=len(x),train_s=train_s,add_s=add_s,write_s=write_s,native_bytes=archive.stat().st_size,metadata_bytes=(ROOT/"frozen-real-plan.json").stat().st_size,peak_working_set_bytes=psutil.Process().memory_info().peak_wset),indent=2))
def measure():
    t=time.perf_counter();idx=faiss.read_index(str(archive));open_s=time.perf_counter()-t
    q=normalize(np.load(ROOT/"queries-real-dev.npy"));ref=json.loads((ROOT/"rss-corrected"/"real-search.json").read_text())["npy-resident"]["ids"]
    idx.search(q[:1],10);a=[];b=[]
    for v in q:
        t=time.perf_counter();idx.search(v[None],10);a.append((time.perf_counter()-t)*1000)
    for _ in range(3):
        t=time.perf_counter();s,i=idx.search(q,10);b.append((time.perf_counter()-t)*1000)
    out=dict(open_s=open_s,single_p95_ms=float(np.percentile(a,95)),batch32_p95_ms=float(np.percentile(b,95)),original_fp16_R10=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(ref,i)])),peak_working_set_bytes=psutil.Process().memory_info().peak_wset,query_n=len(q))
    (ROOT/"faiss-sq8-search.json").write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",choices=["build","measure"]);a=p.parse_args()
    if a.worker=="build":build()
    elif a.worker=="measure":measure()
    else:
        for w in ("build","measure"):
            subprocess.run([sys.executable,"-B",__file__,"--worker",w],cwd=ROOT,check=True)

