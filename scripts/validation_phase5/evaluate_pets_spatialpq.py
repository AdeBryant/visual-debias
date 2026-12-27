"""Frozen cross-family Oxford-IIIT Pet foreground/cache/retrieval benchmark."""
from pathlib import Path
import argparse,json,time,hashlib,statistics
import numpy as np
import faiss,zarr
from sklearn.linear_model import LogisticRegression
from visual_debias import SpatialPQCodec,SpatialPQIndex,SpatialPQCollection,SpatialPQArray
P=Path('pets')
p=argparse.ArgumentParser();p.add_argument('--model',choices=['dinov2','clip'],required=True);a=p.parse_args()
plan=json.loads((P/'plan.json').read_text());src=P/f'features-{a.model}';dest=P/f'eval-{a.model}-v1';dest.mkdir(exist_ok=False)
faiss.omp_set_num_threads(4)
SEED=20261227;train=plan['selected']['train'];test=plan['selected']['test'];C=384 if a.model=='dinov2' else 768;B=16 if a.model=='dinov2' else 8
rng=np.random.default_rng(SEED)
def read(n):return np.load(src/f'{n}.npy',mmap_mode='r',allow_pickle=False)
def label(n):return np.load(src/f'{n}-labels.npy',allow_pickle=False)
def norm(x):
 x=np.asarray(x,dtype=np.float32);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def nbytes(d):
 d=Path(d);return d.stat().st_size if d.is_file() else sum(p.stat().st_size for p in d.rglob('*') if p.is_file())
def save(p,x):np.save(p,x,allow_pickle=False)
xx=[];yy=[]
for i in train:
 n=i['name'];f=read(n).reshape(-1,C);y=label(n).ravel()
 for k in (0,1):
  ids=np.flatnonzero(y==k);q=rng.choice(ids,min(128,len(ids)),replace=False)
  xx.append(np.asarray(f[q],np.float32));yy.append(y[q])
head=LogisticRegression(max_iter=300,random_state=SEED).fit(np.concatenate(xx),np.concatenate(yy))
# Identical train-only sample indices and normalized features used for both
# global and spatial calibration. Spatial uses residuals to per-block anchors.
rng=np.random.default_rng(SEED)
samp=[]
for i in train:
 x=read(i['name']).reshape(-1,C);ids=rng.choice(len(x),min(len(x),256),replace=False);samp.append(norm(x[ids]))
X=np.concatenate(samp);mean=X.mean(0);Xc=X-mean
v,V=np.linalg.eigh((Xc.T@Xc/len(Xc)).astype(np.float64));V=V[:,::-1].astype(np.float32)
del Xc
def task(f,y,base=None):
 pred=head.predict(f.reshape(-1,C).astype(np.float32)).reshape(y.shape);ok=y>=0
 iou=[]
 for k in (0,1):
  i=np.sum((pred==k)&(y==k)&ok);u=np.sum(((pred==k)|(y==k))&ok);iou.append(float(i/u) if u else None)
 return pred,{'miou':float(np.mean([x for x in iou if x is not None])),
              'fg_iou':iou[1],'accuracy':float(np.mean(pred[ok]==y[ok])),
              'agreement':float(np.mean(pred[ok]==base[ok])) if base is not None else 1.}
def top10(f,q):
 # stable row-major tie handling after cosine scores, matching index policy
 score=norm(f.reshape(-1,C))@norm(q[None])[0]
 return np.lexsort((np.arange(len(score)),-score))[:10]
def retrieval(ids,orig,y,cls):
 return {'r10':len(set(ids.tolist())&set(orig.tolist()))/10.,'p10':float(np.mean(y.ravel()[ids]==cls))}
def boot(ds,base,key):
 # Group bootstrap by animal breed to avoid treating tokens as independent.
 groups=sorted({x['breed'] for x in ds});diff=[]
 for g in groups:
  z=[d[key]-b[key] for d,b in zip(ds,base) if d['breed']==g and d[key] is not None and b[key] is not None]
  if z:diff.append(np.mean(z))
 r=np.random.default_rng(SEED);diff=np.asarray(diff)
 b=diff[r.integers(0,len(diff),(5000,len(diff)))].mean(1)
 return [float(np.mean(diff)),float(np.quantile(b,.025)),float(np.quantile(b,.975))]
def stats(rows,base=None):
 keys=['miou','fg_iou','accuracy','agreement','roi_ms','open_ms','r10','p10']
 ans={m:float(np.mean([d[m] for d in rows if d.get(m) is not None])) for m in keys if any(d.get(m) is not None for d in rows)}
 if base:
  for m in ('miou','fg_iou','accuracy'):
   ans[m+'_difference_bootstrap_breed']=boot(rows,base,m)
 return ans
def fixed_rois(shape,n):
 h,w,_=shape;q=np.random.default_rng(int(hashlib.sha256((str(SEED)+n).encode()).hexdigest()[:8],16));r=8 if a.model=='dinov2' else 4
 return [(int(q.integers(h-r+1)),int(q.integers(w-r+1)),r) for _ in range(4)]
def roi_time(readfn,rois):
 ts=[]
 for y,x,r in rois:
  t=time.perf_counter();v=np.array(readfn(y,x,r),dtype=np.float32,copy=True);assert v.shape==(r,r,C);ts.append((time.perf_counter()-t)*1000)
 return float(np.median(ts))
partner={}
for j in range(0,len(test),2):
 n,m=test[j]['name'],test[j+1]['name'];assert test[j]['breed']==test[j+1]['breed'];partner[n]=m;partner[m]=n
queries={};preds={};baserows=[];zrows=[];zt=dest/'zarr';zt.mkdir()
# All query selection and raw rankings fixed before any compressed result.
for item in test:
 n=item['name'];start=time.perf_counter();f=read(n);raw_open=(time.perf_counter()-start)*1000;y=label(n);pred,metrics=task(f,y);preds[n]=pred
 qf=read(partner[n]).reshape(-1,C);qy=label(partner[n]).ravel();r=np.random.default_rng(int(hashlib.sha256(('query'+n).encode()).hexdigest()[:8],16))
 qs=[]
 for k in (0,1):
  ids=np.flatnonzero(qy==k)
  if len(ids):
   q=np.array(qf[int(r.choice(ids))],np.float32);orig=top10(f,q);qs.append((q,k,orig))
 queries[n]=qs
 raw_t=roi_time(lambda y,x,r:f[y:y+r,x:x+r],fixed_rois(f.shape,n))
 vals=[retrieval(o,o,y,k) for q,k,o in qs]
 metrics.update({'name':n,'breed':item['breed'],'open_ms':raw_open,'roi_ms':raw_t,'query_count':len(qs),'r10':1.0 if qs else None,'p10':float(np.mean([v['p10'] for v in vals])) if vals else None})
 baserows.append(metrics)
 # Lossless Zarr collection uses one array per image; no compressed-codebook costs.
 zp=zt/n;z=zarr.create_array(str(zp),shape=f.shape,dtype=f.dtype,chunks=(min(B,f.shape[0]),min(B,f.shape[1]),C),compressors=[zarr.codecs.ZstdCodec(level=3)])
 z[:]=f;del z;t0=time.perf_counter();z=zarr.open_array(str(zp),mode='r');op=(time.perf_counter()-t0)*1000
 zz=z[:];assert np.array_equal(zz,f)
 zmetric=dict(metrics);zmetric.update({'open_ms':op,'roi_ms':roi_time(lambda y,x,r:z[y:y+r,x:x+r],fixed_rois(f.shape,n))})
 zrows.append(zmetric)
print('baseline',a.model,stats(baserows),flush=True)
res={'model':a.model,'train_images':len(train),'test_images':len(test),'n_training_vectors':len(X),
     'npy_bytes':sum(nbytes(src/f"{i['name']}.npy") for i in test),'zarr_bytes':nbytes(zt),
     'npy':stats(baserows),'zarr':stats(zrows),'baseline_rows':baserows,'zarr_rows':zrows,'profiles':[]}
for profile,rank in [('quarter',C//4),('half',C//2)]:
 print('fit',profile,rank,flush=True);t=time.perf_counter()
 sp=SpatialPQCodec.fit((read(i['name']) for i in train),rank=rank,block_size=B,centroids=256,samples_per_map=256,iterations=8,seed=SEED)
 fit_sp=time.perf_counter()-t
 # Independent mature Faiss PQ, train-only global PCA and 2D subquantizers.
 t=time.perf_counter();basis=np.ascontiguousarray(V[:,:rank]);Y=np.ascontiguousarray((X-mean)@basis)
 pq=faiss.ProductQuantizer(rank,rank//2,8);pq.cp.niter=8;pq.cp.nredo=1;pq.cp.seed=SEED
 pq.train(Y);fit_gl=time.perf_counter()-t;del Y
 root=dest/profile;root.mkdir();stand=root/'standalone';stand.mkdir();gl=root/'global';gl.mkdir();shared=gl/'dict';shared.mkdir()
 save(shared/'basis.npy',basis);save(shared/'mean.npy',mean)
 save(shared/'books.npy',faiss.vector_to_array(pq.centroids).reshape(rank//2,256,2))
 gd={};spitems={};gst=0.;sst=0.
 for item in test:
  n=item['name'];f=read(n);t=time.perf_counter()
  gg=gl/n;gg.mkdir();codes=pq.compute_codes(np.ascontiguousarray((norm(f.reshape(-1,C))-mean)@basis));save(gg/'codes.npy',codes)
  recon=mean+pq.decode(codes)@basis.T;den=np.linalg.norm(recon,axis=1).astype(np.float32);save(gg/'norm.npy',den)
  (gg/'index.json').write_text(json.dumps({'shape':f.shape,'rank':rank,'dictionary':'../dict'}));gst+=time.perf_counter()-t
  t=time.perf_counter()
  with sp.encode(f,stand/n):pass
  sst+=time.perf_counter()-t;spitems[n]=stand/n
 t=time.perf_counter();coll=SpatialPQCollection.pack(spitems,root/'collection');pack=time.perf_counter()-t
 gr=[];sr=[];qs_full=[];qs_cert=[];qs_readfull=[];qs_readcert=[];checks=0;fail=0
 for item in test:
  n=item['name'];f=read(n);y=label(n);gg=gl/n;h,w=f.shape[:2];rois=fixed_rois(f.shape,n)
  t=time.perf_counter();codes=np.load(gg/'codes.npy',mmap_mode='r',allow_pickle=False);den=np.load(gg/'norm.npy',mmap_mode='r',allow_pickle=False);op=(time.perf_counter()-t)*1000
  def groi(y,x,r):
   ids=(np.arange(y,y+r)[:,None]*w+np.arange(x,x+r)[None,:]).ravel()
   return ((mean+pq.decode(np.ascontiguousarray(codes[ids]))@basis.T)/den[ids,None]).reshape(r,r,C)
  gt=roi_time(groi,rois);g=((mean+pq.decode(np.array(codes))@basis.T)/den[:,None]).reshape(h,w,C)
  gp,gmetric=task(g,y,preds[n]);gv=[retrieval(top10(g,q),o,y,k) for q,k,o in queries[n]]
  gmetric.update({'name':n,'breed':item['breed'],'open_ms':op,'roi_ms':gt,'r10':float(np.mean([v['r10'] for v in gv])) if gv else None,'p10':float(np.mean([v['p10'] for v in gv])) if gv else None})
  gr.append(gmetric)
  t=time.perf_counter()
  with coll.open_index(n) as index:
   op=(time.perf_counter()-t)*1000
   rt=roi_time(lambda yy,xx,r:index.decode_roi(yy,xx,yy+r,xx+r),rois)
   x=index.decode_roi(0,0,h,w);pred,m=task(x,y,preds[n])
   vv=[]
   for q,k,o in queries[n]:
    full=index.search(q,mode='full');cert=index.search(q,mode='certified');checks+=1
    if not np.array_equal(full.coordinates,cert.coordinates) or not np.allclose(full.scores,cert.scores,rtol=0,atol=1e-12):fail+=1
    ids=cert.coordinates[:,0]*w+cert.coordinates[:,1];vv.append(retrieval(ids,o,y,k))
    qs_full.append(full.elapsed_seconds*1000);qs_cert.append(cert.elapsed_seconds*1000);qs_readfull.append(full.read_bytes);qs_readcert.append(cert.read_bytes)
   m.update({'name':n,'breed':item['breed'],'open_ms':op,'roi_ms':rt,'r10':float(np.mean([v['r10'] for v in vv])) if vv else None,'p10':float(np.mean([v['p10'] for v in vv])) if vv else None})
   sr.append(m)
 rec={'profile':profile,'rank':rank,'global_bytes':nbytes(gl),'spatial_collection_bytes':coll.storage_bytes,
     'spatial_standalone_bytes':nbytes(stand),'fit_seconds':{'spatial':fit_sp,'global_pq_after_pca':fit_gl},
     'encode_seconds':{'spatial':sst,'global':gst,'pack':pack},'global':stats(gr,baserows),'spatial':stats(sr,baserows),
     'global_rows':gr,'spatial_rows':sr,'certified_queries':checks,'certified_disagreements':fail,
     'same_code_query':{'full_median_ms':float(np.median(qs_full)),'certified_median_ms':float(np.median(qs_cert)),
     'full_mean_returned_suffix_bytes':float(np.mean(qs_readfull)),'certified_mean_returned_suffix_bytes':float(np.mean(qs_readcert))}}
 print('RESULT',a.model,profile,{k:v for k,v in rec.items() if not k.endswith('_rows')},flush=True)
 (root/'summary.json').write_text(json.dumps(rec,indent=2));res['profiles'].append(rec)
(dest/'summary.json').write_text(json.dumps(res,indent=2));print('COMPLETE',a.model,flush=True)
