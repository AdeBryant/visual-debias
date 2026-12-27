"""Same-code exact search comparison on the two frozen full real maps.
POSIX DONTNEED is advisory. Always report proc read_bytes and API suffix bytes
separately; do not claim disk I/O unless proc reports actual reads.
"""
from pathlib import Path
import json,time,os,mmap,statistics,hashlib
import numpy as np
from visual_debias import SpatialPQIndex
P=Path('large');plan=json.loads((P/'plan.json').read_text());src=P/'features';study=P/'cache-study-v1';out=P/'same-code-v1-retry';out.mkdir(exist_ok=False)
def readproc():
 return int(next(s.split()[1] for s in Path('/proc/self/io').read_text().splitlines() if s.startswith('read_bytes:')))
def evict(index):
 # Unmap the suffix pages from our persistent mmap, advise kernel to drop
 # cached clean pages from only this file. This is not global cache flushing.
 index.suffix._mmap.madvise(mmap.MADV_DONTNEED)
 fd=os.open(index.path/'suffix.npy',os.O_RDONLY)
 try:os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
 finally:os.close(fd)
def run(index,q,mode,cold):
 if cold:evict(index)
 before=readproc();t=time.perf_counter()
 r=index.search(q,k=10,mode=mode)
 elapsed=(time.perf_counter()-t)*1000;after=readproc()
 return r,{'wall_ms':elapsed,'engine_ms':r.elapsed_seconds*1000,'suffix_api_bytes':r.read_bytes,'process_physical_read_bytes':after-before,'range_requests':r.range_requests,'candidate_count':r.candidate_count}
def summary(xs):
 return {k:{'median':float(np.median([x[k] for x in xs])),'mean':float(np.mean([x[k] for x in xs])),'p95':float(np.percentile([x[k] for x in xs],95))} for k in ("wall_ms","engine_ms","suffix_api_bytes","process_physical_read_bytes","range_requests","candidate_count")}
def original_reference(gallery,queries,k=10):
 # Full raw FP16 cosine comparator, bounded block working set.
 flat=gallery.reshape(-1,gallery.shape[-1]);q=np.stack([v for _,v in queries]).astype(np.float32)
 q/=np.linalg.norm(q,axis=1,keepdims=True)
 best_ids=[np.empty(0,np.int64) for _ in q];best_scores=[np.empty(0,np.float32) for _ in q]
 for start in range(0,len(flat),8192):
  x=np.asarray(flat[start:start+8192],np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
  score=x@q.T;ids=np.arange(start,start+len(x))
  for j in range(len(q)):
   a=np.r_[best_ids[j],ids];v=np.r_[best_scores[j],score[:,j]]
   result=np.lexsort((a,-v))[:k];best_ids[j]=a[result];best_scores[j]=v[result]
 return best_ids

def sample_memory(index,q,mode):
 # Separate sampled engineering observation, not used for timings above.
 import threading,gc,psutil
 gc.collect();p=psutil.Process();before=p.memory_info().rss;rss=[before];stop=threading.Event()
 def sampling():
  while not stop.wait(.002):rss.append(p.memory_info().rss)
 th=threading.Thread(target=sampling);th.start()
 try:index.search(q,k=10,mode=mode)
 finally:stop.set();th.join();rss.append(p.memory_info().rss)
 return {'before_bytes':before,'sampled_peak_bytes':max(rss),'peak_increment_bytes':max(rss)-before,'samples':len(rss)}
res=[]
for i,n in enumerate(plan['test']):
 partner=plan['test'][1-i];f=np.load(src/(partner+'.npy'),mmap_mode='r');y=np.load(src/(partner+'-labels.npy'));names=[]
 rng=np.random.default_rng(20261227+i)
 for c in range(5):
  ids=np.flatnonzero(y.ravel()==c)
  for k in rng.choice(ids,min(4,len(ids)),replace=False):
   names.append((int(c),np.array(f[k//f.shape[1],k%f.shape[1]],dtype=np.float32)))
 gallery=np.load(src/(n+'.npy'),mmap_mode="r");gy=np.load(src/(n+'-labels.npy')).ravel()
 orig=original_reference(gallery,names);quality=[]
 # Freeze same query set for both modes and both cache conditions.
 start=time.perf_counter()
 with SpatialPQIndex.open(study/f'scene-{i:02d}'/'spatial') as index:
  op=(time.perf_counter()-start)*1000
  index.search(names[0][1],mode='full')
  rows=[];disagreements=0;checks=0
  for condition in ['warm','cold_advised']:
   for j,(cls,q) in enumerate(names):
    modes=['full','certified'] if (j+i)%2==0 else ['certified','full'];rs={}
    for mode in modes:
     r,z=run(index,q,mode,condition=='cold_advised');rs[mode]=r;rows.append({'condition':condition,'query':j,'class':cls,'mode':mode,**z})
    checks+=1
    if condition=='warm':
     ids=rs['certified'].coordinates[:,0]*index.shape[1]+rs['certified'].coordinates[:,1]
     quality.append({'class':cls,'raw_semantic_p10':float(np.mean(gy[orig[j]]==cls)),
                      'compressed_semantic_p10':float(np.mean(gy[ids]==cls)),
                      'original_neighbor_r10':len(set(ids.tolist())&set(orig[j].tolist()))/10.})
    if not np.array_equal(rs['full'].coordinates,rs['certified'].coordinates) or not np.allclose(rs['full'].scores,rs['certified'].scores,atol=1e-12,rtol=0):disagreements+=1
   print(n,condition,'done',len(names),flush=True)
  record={'scene':n,'shape':index.shape,'open_verify_ms':op,'suffix_bytes':(index.path/'suffix.npy').stat().st_size,
          'full_geometry_tables_bytes':sum(x.nbytes for x in (index.order,index.inverse,index.block_ids)),
          'ordered_exact_checks':checks,'disagreements':disagreements,
          'quality':quality,'quality_mean':{k:float(np.mean([x[k] for x in quality])) for k in ('raw_semantic_p10','compressed_semantic_p10','original_neighbor_r10')},
          'sampled_rss_warm_separate':{m:sample_memory(index,names[0][1],m) for m in ('full','certified')},
          'summary':{cond:{m:summary([x for x in rows if x['condition']==cond and x['mode']==m]) for m in ['full','certified']} for cond in ['warm','cold_advised']},'rows':rows}
  res.append(record)
 (out/f'scene-{i:02d}.json').write_text(json.dumps(record,indent=2));print(n,record['summary'],flush=True)
(out/'summary.json').write_text(json.dumps(res,indent=2));print('COMPLETE',flush=True)
