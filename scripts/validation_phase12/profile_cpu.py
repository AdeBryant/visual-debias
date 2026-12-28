"""Frozen Phase12 profiling, not product implementation."""
import sys,time,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;P11=ROOT.parent/"phase11-scale-v1";P10=ROOT.parent/"phase10-anomalydino-v1"
sys.path[:0]=[str(P10/"deps"),str(P10/"package")]
import faiss
from visual_debias import open_feature_array
from visual_debias.raw_feature import _decode
faiss.omp_set_num_threads(4)
q=np.ascontiguousarray(np.load(P11/"queries-real-dev.npy"),dtype=np.float32);faiss.normalize_L2(q)
gallery=sorted((P11/"gallery").glob("*/int8"))
chunk=32768;d=384
def measure(mode):
    t0=time.perf_counter();stages={k:0. for k in ("open_verify","decode","normalize","faiss_add","faiss_search","merge","close")};total=0
    s=np.empty((len(q),0),np.float32);i=np.empty((len(q),0),np.int64)
    def t(k,begin):stages[k]+=time.perf_counter()-begin
    for p in gallery:
        begin=time.perf_counter();a=open_feature_array(p);t("open_verify",begin)
        for st in range(0,a.valid_rows,chunk):
            end=min(st+chunk,a.valid_rows);begin=time.perf_counter()
            if mode=="gather":
                v=a._decode_rows(np.arange(st,end,dtype=np.int64))
            elif mode=="slice":
                v=_decode(a._a["codes"][st:end],a._a["offset"][st:end],a._a["scale"][st:end],a.bits,a.shape[2])
            else:raise ValueError(mode)
            t("decode",begin);begin=time.perf_counter();v=np.ascontiguousarray(v,dtype=np.float32);faiss.normalize_L2(v);t("normalize",begin)
            begin=time.perf_counter();idx=faiss.IndexFlatIP(d);idx.add(v);t("faiss_add",begin)
            begin=time.perf_counter();score,ids=idx.search(q,10);t("faiss_search",begin)
            begin=time.perf_counter();cs=np.concatenate((s,score),1);ci=np.concatenate((i,ids+total),1)
            order=np.stack([np.lexsort((ii,-ss))[:10] for ss,ii in zip(cs,ci)])
            s=np.take_along_axis(cs,order,axis=1);i=np.take_along_axis(ci,order,axis=1);total+=len(v);t("merge",begin)
        begin=time.perf_counter();a.close();t("close",begin)
    return dict(wall_s=time.perf_counter()-t0,stages_s=stages,ids=i.tolist(),scores=s.tolist(),rows=total)
results={mode:[] for mode in ("gather","slice")}
for sequence in (("gather","slice"),("slice","gather"),("gather","slice")):
    for mode in sequence:
        x=measure(mode);results[mode].append(x);print(mode,x["wall_s"],x["stages_s"],flush=True)
reference=np.array(results["gather"][0]["ids"]);reference_scores=np.array(results["gather"][0]["scores"])
for g in results.values():
    for r in g:
        r["ordered_matches"]=int(np.sum(np.all(np.array(r.pop("ids"))==reference,axis=1)))
        r["max_score_delta"]=float(np.max(np.abs(np.array(r.pop("scores"))-reference_scores)))
(ROOT/"profile-cpu.json").write_text(json.dumps(results,indent=2))

