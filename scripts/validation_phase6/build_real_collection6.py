"""Frozen real-map collection build and query manifest. No test-selected query vectors."""
from pathlib import Path
import time,json,hashlib
import numpy as np
from visual_debias import SpatialPQCodec,SpatialPQIndex,SpatialPQCollection
P=Path('large');plan=json.loads((P/'plan.json').read_text());src=P/'features';out=P/'stage6-v1';out.mkdir(exist_ok=False)
SEED=20261227
train=plan['train'];test=plan['test']
def read(n):return np.load(src/f'{n}.npy',mmap_mode='r',allow_pickle=False)
def lab(n):return np.load(src/f'{n}-labels.npy',allow_pickle=False)
rng=np.random.default_rng(SEED);queries=[];meta=[]
# fixed four query vectors per known label from train-only source maps.
for cls in range(5):
 items=[]
 for n in train:
  y=lab(n);ids=np.flatnonzero(y.ravel()==cls)
  if len(ids):items.append((n,y.shape[1],ids))
 count=sum(len(x[2]) for x in items);chosen=rng.choice(count,min(4,count),replace=False)
 for v in chosen:
  for n,w,ids in items:
   if v<len(ids):
    y,x=divmod(int(ids[v]),w);queries.append(np.array(read(n)[y,x],np.float32));meta.append({'source':n,'y':y,'x':x,'class':cls});break
   v-=len(ids)
np.save(out/'queries.npy',np.stack(queries),allow_pickle=False)
# HTTP subset fixed first query per class (not selected from test results).
first=[next(i for i,m in enumerate(meta) if m['class']==c) for c in sorted({m['class'] for m in meta})]
np.save(out/'http-queries.npy',np.stack(queries)[first],allow_pickle=False)
(out/'query_manifest.json').write_text(json.dumps({'seed':SEED,'query_roles':'train-only, performance/exact parity not independent task labels',
    'queries':meta,'http_indices':first},indent=2))
t=time.perf_counter()
codec=SpatialPQCodec.fit((read(n) for n in train),rank=96,block_size=16,centroids=256,samples_per_map=3000,iterations=8,seed=SEED)
fit=time.perf_counter()-t;codec.save(out/'calibration.npz')
items={};rows=[]
for j,n in enumerate(test):
 f=read(n);path=out/f'scene-{j:02d}';t=time.perf_counter()
 with codec.encode(f,path) as idx:
    rec={'name':n,'scene':path.name,'shape':idx.shape,'original_bytes':(src/f'{n}.npy').stat().st_size,'index_bytes':idx.storage_bytes,'encode_seconds':time.perf_counter()-t}
 print(rec,flush=True);rows.append(rec);items[f'scene-{j:02d}']=path
t=time.perf_counter();coll=SpatialPQCollection.pack(items,out/'collection');pack=time.perf_counter()-t
summary={'fit_seconds':fit,'pack_seconds':pack,'collection_bytes':coll.storage_bytes,'tokens':sum(x['shape'][0]*x['shape'][1] for x in rows),'scenes':rows,'query_count':len(queries)}
(out/'build-summary.json').write_text(json.dumps(summary,indent=2));print('DONE',summary,flush=True)
