"""Development-only diagnostic: conservative original-space candidate bound.
No new codec or production guarantee; assumes original raw features available.
"""
from pathlib import Path
import sys,os,json
import numpy as np
ROOT=Path(os.environ["VISUAL_DEBIAS_PHASE8_ROOT"]).resolve()
OLD=Path(os.environ["VISUAL_DEBIAS_PHASE7_ROOT"]).resolve()
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"validation_phase7"));os.chdir(OLD)
import benchmark_slideflow as slide
from visual_debias.raw_feature import RawFeatureArray
slide.RUN=Path("slideflow-pilot-level0")
x,v,*_=slide.get(slide.DEV);q,_=slide.query_plan()
with RawFeatureArray(ROOT/"production-wsi"/slide.DEV) as r:rec=r[:][v].astype(np.float64)
raw=x[v].astype(np.float64)
def normalize(a):return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-30)
raw=normalize(raw);rec=normalize(rec)
# Upper-rounded Float32 per-vector conservative radius, extra 1e-12 for ranking arithmetic.
err=np.linalg.norm(raw-rec,axis=1);rad=np.nextafter(err.astype(np.float32),np.float32(np.inf)).astype(np.float64)+1e-12
k=10;counts=[];proof=[];top20=[]
for a in q:
 a=a.astype(np.float64);a/=np.linalg.norm(a);s=rec@a;truth=raw@a
 stable=np.lexsort((np.arange(len(s)),-s));best=np.lexsort((np.arange(len(s)),-truth))[:k]
 # Original source is read for preliminary coarse top k to get a valid true lower bound.
 seed=stable[:k];threshold=min(truth[seed])
 candidate=np.flatnonzero(s+rad>=threshold-1e-12)
 chosen=candidate[np.lexsort((candidate,-truth[candidate]))[:k]]
 proof.append(bool(np.array_equal(chosen,best)));counts.append(len(set(seed)|set(candidate)))
 top20.append(len(set(stable[:20])&set(best))/k)
out={"dev_scene":slide.DEV,"gallery":"all QC-valid native tiles, no labels needed","n":len(raw),"queries":len(q),"bounded_match_count":sum(proof),
"candidate_n_median":float(np.median(counts)),"candidate_n_p95":float(np.percentile(counts,95)),"candidate_n_max":max(counts),"top20_empirical_coverage":float(np.mean(top20)),"radius_bytes_per_row":4,"radius_median":float(np.median(rad)),
"note":"Original FP32 archive is assumed available. Candidate count only, not storage or latency win. Original archive bytes and I/O would need charging for any deployment claim. No test-set reuse for refinement tuning."}
(ROOT/"refinement-dev.json").write_text(json.dumps(out,indent=2),encoding="utf-8");print(out)


