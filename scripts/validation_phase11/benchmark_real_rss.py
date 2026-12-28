"""Fresh-process resident and bounded exact-reconstruction retrieval on real prior DINO grids."""
from pathlib import Path
import sys,json,time,subprocess,os,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np,psutil
ROOT=Path(__file__).resolve().parent; RESULT=ROOT/"rss-corrected"; RESULT.mkdir(exist_ok=True)
P3=ROOT.parent/"feature-codec-phase3-dev-v1";P10=ROOT.parent/"phase10-anomalydino-v1"
sys.path[:0]=[str(P10/"deps"),str(P10/"package")]
import faiss,zarr
from visual_debias import open_feature_array
plan=json.loads((ROOT/"frozen-real-plan.json").read_text());build=json.loads((ROOT/"real-build.json").read_text())
real=P3/"heldout-S-quality-v1"/"S"/"fp16";n=sum(a["rows"] for a in plan["gallery"]);d=384
q=np.ascontiguousarray(np.load(ROOT/"queries-real-dev.npy"),dtype=np.float32);faiss.normalize_L2(q)
def normalize(v):
    x=np.array(v,dtype=np.float32,order="C",copy=True);faiss.normalize_L2(x);return x
def blocks(fmt,chunk,monolithic=False):
    for scene in plan["gallery"]:
        name=Path(scene["source"]).stem;N=scene["rows"];sub=ROOT/"gallery"/name
        if fmt=="npy":
            a=np.load(real/scene["source"],mmap_mode="r").reshape(-1,d)
            for start in range(0,N,N if monolithic else chunk):
                yield normalize(a[start:min(N,start+(N if monolithic else chunk))])
        elif fmt=="zarr":
            a=zarr.open_array(str(sub/"fp16.zarr"),mode="r")
            for start in range(0,N,N if monolithic else chunk):
                yield normalize(a[start:min(N,start+(N if monolithic else chunk))])
        else:
            with open_feature_array(sub/fmt) as a:
                if monolithic:yield normalize(a[:].reshape(-1,d))
                else:
                    for batch in a.iter_rows(chunk_rows=chunk):
                        v=np.ascontiguousarray(batch.values,dtype=np.float32);faiss.normalize_L2(v);yield v
def stat(vals):return {"mean":float(np.mean(vals)),"p50":float(np.median(vals)),"p95":float(np.percentile(vals,95))}
def keep(d1,i1,d2,i2,k=10):
    ds=np.concatenate((d1,d2),axis=1);ix=np.concatenate((i1,i2),axis=1)
    outd=[];outi=[]
    for scores,ids in zip(ds,ix):
        order=np.lexsort((ids,-scores))[:k];outd.append(scores[order]);outi.append(ids[order])
    return np.asarray(outd),np.asarray(outi)
def streamed(fmt,queries,chunk=32768):
    offset=0;s=np.empty((len(queries),0),dtype=np.float32);ids=np.empty((len(queries),0),dtype=np.int64)
    for v in blocks(fmt,chunk):
        idx=faiss.IndexFlatIP(d);idx.add(v)
        dis,ii=idx.search(queries,10);s,ids=keep(s,ids,dis,ii+offset)
        offset+=len(v)
    assert offset==n;return s,ids
def worker(fmt,mode):
    faiss.omp_set_num_threads(4);chunk=32768 if mode=="stream-query" else 4096
    rss0=psutil.Process().memory_info().rss;out={"fmt":fmt,"mode":mode,"rows":n,"dim":d,"rss_start_bytes":rss0,"chunk_rows":chunk}
    archive=sum((v["fp16_npy"] if fmt=="npy" else v["variants"]["fp16_zarr" if fmt=="zarr" else fmt]["bytes"]) for v in build.values())
    out["stored_bytes"]=archive
    if mode=="stream-query":
        # Sequential complete scan per request; decoded input blocks only, no persistent Flat index.
        t=time.perf_counter();s,i=streamed(fmt,q,chunk);out["batch32_ms"]=(time.perf_counter()-t)*1000
        times=[]
        for a in q[:4]:
            t=time.perf_counter();streamed(fmt,a[None],chunk);times.append((time.perf_counter()-t)*1000)
        out["single_ms"]=stat(times);out["single_n"]=4;out["input_logical_payload_per_scan_bytes"]=archive
    else:
        t=time.perf_counter();idx=faiss.IndexFlatIP(d)
        for v in blocks(fmt,chunk,monolithic=(mode=="monolithic")):idx.add(v)
        assert idx.ntotal==n
        out["build_s"]=time.perf_counter()-t;out["index_vector_payload_bytes"]=n*d*4
        out["rss_after_build_bytes"]=psutil.Process().memory_info().rss
        idx.search(q[:1],10)
        t1=[];t8=[];t32=[]
        for a in q:
            t=time.perf_counter();idx.search(a[None],10);t1.append((time.perf_counter()-t)*1000)
        for start in range(0,len(q),8):
            t=time.perf_counter();idx.search(q[start:start+8],10);t8.append((time.perf_counter()-t)*1000)
        for rep in range(3):
            t=time.perf_counter();s,i=idx.search(q,10);t32.append((time.perf_counter()-t)*1000)
        out.update(single_ms=stat(t1),batch8_ms=stat(t8),batch32_ms=stat(t32))
        if mode=="resident":
            def one(j):
                faiss.omp_set_num_threads(1)
                t=time.perf_counter();ss,ii=idx.search(q[j:j+8],10)
                return (time.perf_counter()-t)*1000,ss,ii
            t=time.perf_counter()
            with ThreadPoolExecutor(max_workers=4) as pool:a=list(pool.map(one,range(0,len(q),8)))
            wall=(time.perf_counter()-t)*1000;out["concurrent_4x8_wall_ms"]=wall;out["concurrent_4x8_request_ms"]=stat([x[0] for x in a]);out["concurrent_qps"]=len(q)/(wall/1000)
            ci=np.concatenate([x[2] for x in a]);out["concurrent_ordered_match"]=int(np.sum(np.all(ci==i,axis=1)))
    out["rss_after_queries_bytes"]=psutil.Process().memory_info().rss; out["self_os_peak_working_set_bytes"]=psutil.Process().memory_info().peak_wset
    out["scores"]=s.tolist();out["ids"]=i.tolist()
    (RESULT/f"worker-{fmt}-{mode}.json").write_text(json.dumps(out,indent=2));print(fmt,mode,{k:v for k,v in out.items() if k not in ("scores","ids")},flush=True)
def parent():
    cases=[(f,"resident") for f in ("npy","zarr","int4","int8")]+[("int4","monolithic"),("int8","monolithic")]+[(f,"stream-query") for f in ("npy","zarr","int4","int8")]
    out={}
    for fmt,mode in cases:
        k=fmt+"-"+mode;f=RESULT/f"worker-{k}.json"
        # Do not rerun a completed job without reason. Monitor actual fresh child RSS, not global system memory.
        if f.exists():raise RuntimeError(f"job already exists: {f}")
        t=time.perf_counter()
        p=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"--fmt",fmt,"--mode",mode],cwd=ROOT)
        proc=psutil.Process(p.pid);peak=0
        while p.poll() is None:
            try:peak=max(peak,proc.memory_info().rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            time.sleep(.02)
        if p.returncode:raise RuntimeError(f"worker failed {k}: {p.returncode}")
        r=json.loads(f.read_text());r["launcher_proxy_peak_bytes_not_worker"]=peak;r["process_wall_s"]=time.perf_counter()-t;out[k]=r
        (RESULT/"real-search-partial.json").write_text(json.dumps(out,indent=2))
    base=np.array(out["npy-resident"]["ids"])
    for k,v in out.items():
        ids=np.array(v["ids"]);fmt=v["fmt"];same=np.array(out[fmt+"-resident"]["ids"])
        v["original_fp16_R10"]=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(base,ids)]))
        v["same_format_resident_ordered_matches"]=int(np.sum(np.all(ids==same,axis=1)))
        v["same_format_resident_score_max_abs_diff"]=float(np.max(np.abs(np.array(v["scores"])-np.array(out[fmt+"-resident"]["scores"]))))
        print(k,"R10",v["original_fp16_R10"],"same",v["same_format_resident_ordered_matches"],flush=True)
    (RESULT/"real-search.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fmt");p.add_argument("--mode");a=p.parse_args()
    if a.fmt:worker(a.fmt,a.mode)
    else:parent()

