"""Post-frozen, storage-only comparator: choose max even global PQ rank
under each previously measured spatial collection byte budget. No labels
used for rank selection, no selection of best test result, all runs retained.
"""
from pathlib import Path
import json,time,hashlib
import numpy as np
import faiss
from sklearn.linear_model import LogisticRegression
P=Path('pets');plan=json.loads((P/'plan.json').read_text());train=plan['selected']['train'];test=plan['selected']['test'];SEED=20261227
faiss.omp_set_num_threads(3)
def norm(x):
 x=np.asarray(x,np.float32);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def size(p):return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
def top(x,q):
 values=norm(x.reshape(-1,x.shape[-1]))@norm(q[None])[0];return np.lexsort((np.arange(len(values)),-values))[:10]
def miou(pred,y):
 ok=y>=0;z=[]
 for k in (0,1):
  i=np.sum((pred==k)&(y==k)&ok);u=np.sum(((pred==k)|(y==k))&ok)
  if u:z.append(i/u)
 return float(np.mean(z))
def boot(rows,key):
 groups=sorted({x['breed'] for x in rows});d=np.array([np.mean([r[key] for r in rows if r['breed']==g]) for g in groups])
 g=np.random.default_rng(SEED);bs=d[g.integers(0,len(d),(5000,len(d)))].mean(1)
 return [float(d.mean()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975))]
Pout=P/'storage-matched-v1';Pout.mkdir(exist_ok=False)
# Compute both model/profile ranks solely from earlier actual bytes and shape,
# before opening any test features or labels in this comparator.
choices={}
for model,C in [('dinov2',384),('clip',768)]:
 prior=json.loads((P/f'eval-{model}-v1/summary.json').read_text())
 N=32 if model=='dinov2' else 14;tokens=N*N*len(test);per_group=tokens+2*C*4+256*2*4
 choices[model]=[]
 for r in prior['profiles']:
  d=r['spatial_collection_bytes']-r['global_bytes']
  extra=max(0,(d-2*len(test))//per_group) # reserve small JSON header increment
  rank=min(C,r['rank']+2*extra)
  choices[model].append({'profile':r['profile'],'rank':rank,'baseline_rank':r['rank'],'target_bytes':r['spatial_collection_bytes'],'per_group_estimated_bytes':per_group})
(Pout/'plan.json').write_text(json.dumps(choices,indent=2));print('frozen',hashlib.sha256((Pout/'plan.json').read_bytes()).hexdigest(),choices,flush=True)
res={}
for model,C in [('dinov2',384),('clip',768)]:
 prior=json.loads((P/f'eval-{model}-v1/summary.json').read_text())
 src=P/f'features-{model}'
 def read(n):return np.load(src/f'{n}.npy',mmap_mode='r',allow_pickle=False)
 def lab(n):return np.load(src/f'{n}-labels.npy',allow_pickle=False)
 xx=[];yy=[];r=np.random.default_rng(SEED)
 for i in train:
  n=i['name'];f=read(n).reshape(-1,C);y=lab(n).ravel()
  for c in (0,1):
   ids=np.flatnonzero(y==c);q=r.choice(ids,min(128,len(ids)),replace=False);xx.append(np.array(f[q],np.float32));yy.append(y[q])
 head=LogisticRegression(max_iter=300,random_state=SEED).fit(np.concatenate(xx),np.concatenate(yy));r=np.random.default_rng(SEED);s=[]
 for i in train:
  x=read(i['name']).reshape(-1,C);ids=r.choice(len(x),min(len(x),256),replace=False);s.append(norm(x[ids]))
 X=np.concatenate(s);mean=X.mean(0);xc=X-mean;_,V=np.linalg.eigh((xc.T@xc/len(X)).astype(np.float64));V=V[:,::-1].astype(np.float32)
 del xc
 # Identical queries and raw classifier validated against previous frozen baseline.
 partner={}
 for j in range(0,len(test),2):
  n,m=test[j]['name'],test[j+1]['name'];partner[n]=m;partner[m]=n
 queries={};basepred={}
 for i,item in enumerate(test):
  n=item['name'];f=read(n);y=lab(n);pred=head.predict(f.reshape(-1,C).astype(np.float32)).reshape(y.shape)
  assert abs(miou(pred,y)-prior['baseline_rows'][i]['miou'])<1e-10
  basepred[n]=pred;qs=[];qf=read(partner[n]).reshape(-1,C);qy=lab(partner[n]).ravel();rr=np.random.default_rng(int(hashlib.sha256(('query'+n).encode()).hexdigest()[:8],16))
  for cls in (0,1):
   ids=np.flatnonzero(qy==cls)
   if len(ids):
    q=np.array(qf[int(rr.choice(ids))],np.float32);qs.append((q,cls,top(f,q)))
  queries[n]=qs
 res[model]=[]
 for option,orig in zip(choices[model],prior['profiles']):
  rank=option['rank'];bb=V[:,:rank].copy();Y=np.ascontiguousarray((X-mean)@bb)
  pq=faiss.ProductQuantizer(rank,rank//2,8);pq.cp.niter=8;pq.cp.nredo=1;pq.cp.seed=SEED
  pq.train(Y);del Y
  d=Pout/f'{model}-{option["profile"]}';d.mkdir();book=d/'dict';book.mkdir()
  np.save(book/'basis.npy',bb);np.save(book/'mean.npy',mean);np.save(book/'books.npy',faiss.vector_to_array(pq.centroids).reshape(rank//2,256,2))
  rows=[]
  for i,item in enumerate(test):
   n=item['name'];f=read(n);y=lab(n);dd=d/n;dd.mkdir()
   codes=pq.compute_codes(np.ascontiguousarray((norm(f.reshape(-1,C))-mean)@bb));np.save(dd/'codes.npy',codes)
   g=mean+pq.decode(codes)@bb.T;den=np.linalg.norm(g,axis=1).astype(np.float32);np.save(dd/'norm.npy',den);g=(g/den[:,None]).reshape(f.shape)
   (dd/'index.json').write_text(json.dumps({'shape':f.shape,'rank':rank,'dictionary':'../dict'}))
   pred=head.predict(g.reshape(-1,C)).reshape(y.shape);m=miou(pred,y);qmetrics=[]
   for q,c,o in queries[n]:
    ids=top(g,q);qmetrics.append((len(set(ids.tolist())&set(o.tolist()))/10,float(np.mean(y.ravel()[ids]==c))))
   rows.append({'name':n,'breed':item['breed'],'miou':m,'global_minus_spatial_miou':m-orig['spatial_rows'][i]['miou'],'original_r10':float(np.mean([q[0] for q in qmetrics])),'semantic_p10':float(np.mean([q[1] for q in qmetrics]))})
  ans={**option,'actual_global_bytes':size(d),'global_miou':float(np.mean([r['miou'] for r in rows])),
       'global_minus_spatial_miou_breed_bootstrap':boot(rows,'global_minus_spatial_miou'),
       'original_r10':float(np.mean([r['original_r10'] for r in rows])),'semantic_p10':float(np.mean([r['semantic_p10'] for r in rows])),
       'spatial_miou':orig['spatial']['miou'],'spatial_r10':orig['spatial']['r10'],'spatial_p10':orig['spatial']['p10'],'rows':rows}
  print(model,{k:v for k,v in ans.items() if k!='rows'},flush=True);res[model].append(ans)
  (d/'summary.json').write_text(json.dumps(ans,indent=2))
(Pout/'summary.json').write_text(json.dumps(res,indent=2));print('DONE',flush=True)
