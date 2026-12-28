"""Bounded exact scan of 10M physical stress rows; no resident 15GB Faiss index."""
from pathlib import Path
import sys,json,time,subprocess,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np,psutil
ROOT=Path(__file__).resolve().parent;P10=ROOT.parent/"phase10-anomalydino-v1"
sys.path[:0]=[str(P10/"deps"),str(P10/"package")]
import faiss,zarr
from visual_debias import open_feature_array
d=384;n=10_000_000
q=np.ascontiguousarray(np.load(ROOT/"queries-real-dev.npy"),dtype=np.float32);faiss.normalize_L2(q)
def normalize(v):
    v=np.array(v,dtype=np.float32,order="C",copy=True);faiss.normalize_L2(v);return v
def blocks(fmt,chunk):
    for sub in sorted((ROOT/"stress10m").glob("shard*")):
        if fmt=="npy":a=np.load(sub/"fp16.npy",mmap_mode="r").reshape(-1,d)
        elif fmt=="zarr":a=zarr.open_array(str(sub/"fp16.zarr"),mode="r")
        else:
            with open_feature_array(sub/"int8") as a:
                for b in a.iter_rows(chunk_rows=chunk):
                    v=np.ascontiguousarray(b.values,dtype=np.float32);faiss.normalize_L2(v);yield v
            continue
        for i in range(0,a.shape[0],chunk):yield normalize(a[i:min(i+chunk,a.shape[0])])
def merge(s,ids,score,indices):
    d0=np.concatenate((s,score),axis=1);i0=np.concatenate((ids,indices),axis=1)
    outd=[];outi=[]
    for v,i in zip(d0,i0):
        order=np.lexsort((i,-v))[:10];outd.append(v[order]);outi.append(i[order])
    return np.asarray(outd),np.asarray(outi)
def scan(fmt,qs,chunk,threads):
    faiss.omp_set_num_threads(threads)
    s=np.empty((len(qs),0),np.float32);ids=np.empty((len(qs),0),np.int64);offset=0
    for v in blocks(fmt,chunk):
        idx=faiss.IndexFlatIP(d);idx.add(v)
        score,ii=idx.search(qs,10);s,ids=merge(s,ids,score,ii+offset);offset+=len(v)
    assert offset==n
    return s,ids
def worker(fmt,chunk):
    build=json.loads((ROOT/"stress-build.json").read_text());key={"npy":"fp16_npy_bytes","zarr":"fp16_zarr_bytes","int8":"int8_bytes"}[fmt]
    stored=sum(v[key] for v in build.values())
    proc=psutil.Process();rss0=proc.memory_info().rss
    t=time.perf_counter();s,i=scan(fmt,q,chunk,4);b32=(time.perf_counter()-t)*1000
    out={"format":fmt,"chunk_rows":chunk,"stored_bytes":stored,"rows":n,"dim":d,"query_n":len(q),"batch32_ms":b32,"scores":s.tolist(),"ids":i.tolist(),"rss_start_bytes":rss0}
    # Alternate INT8 chunk is exact same-code reference; do not repeat expensive timing modes.
    if chunk==32768:
        times=[]
        for j in (0,1):
            t=time.perf_counter();ss,ii=scan(fmt,q[j:j+1],chunk,4);times.append((time.perf_counter()-t)*1000)
        out["single_ms"]=times
        t=time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as ex:
            f=[ex.submit(scan,fmt,q[j:j+8],chunk,2) for j in (0,8)]
            a=[x.result() for x in f]
        wall=(time.perf_counter()-t)*1000;ci=np.concatenate([a0[1] for a0 in a])
        out["concurrent_2x8_wall_ms"]=wall;out["concurrent_2x8_ordered_match_to_b32"]=int(np.sum(np.all(ci==i[:16],axis=1)));out["concurrent_two_scan_logical_bytes"]=2*stored
    out["self_os_peak_working_set_bytes"]=proc.memory_info().peak_wset
    (ROOT/f"stress-worker-{fmt}-{chunk}.json").write_text(json.dumps(out,indent=2))
    print(fmt,chunk,{k:v for k,v in out.items() if k not in ("scores","ids")},flush=True)
def parent():
    partial=ROOT/"stress-search-partial.json"
    out=json.loads(partial.read_text()) if partial.exists() else {}
    for fmt,chunk in (("npy",32768),("zarr",32768),("int8",32768),("int8",65536)):
        if fmt+"-"+str(chunk) in out:continue
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--fmt",fmt,"--chunk",str(chunk)]
        t=time.perf_counter();subprocess.run(cmd,cwd=ROOT,check=True)
        obj=json.loads((ROOT/f"stress-worker-{fmt}-{chunk}.json").read_text());obj["process_wall_s"]=time.perf_counter()-t;out[fmt+"-"+str(chunk)]=obj
        (ROOT/"stress-search-partial.json").write_text(json.dumps(out,indent=2))
    original=np.array(out["npy-32768"]["ids"]);same=np.array(out["int8-32768"]["ids"])
    for k,v in out.items():
        ids=np.array(v["ids"]);v["original_fp16_R10_on_stress_only"]=float(np.mean([len(set(x)&set(y))/10 for x,y in zip(original,ids)]))
        ref=same if v["format"]=="int8" else original
        v["same_format_ordered_matches"]=int(np.sum(np.all(ids==ref,axis=1)))
        print(k,"R10 artificial",v["original_fp16_R10_on_stress_only"],"same",v["same_format_ordered_matches"],flush=True)
    (ROOT/"stress-search.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--fmt");ap.add_argument("--chunk",type=int);a=ap.parse_args()
    if a.fmt:worker(a.fmt,a.chunk)
    else:parent()
