"""Real Slideflow WSI grid fallback, with a frozen CRC/CAMELYON16 pilot.

No third-party code/data are bundled. The public workflow is headless.
"""
from __future__ import annotations
import argparse, time, json, hashlib, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import torch
import torchvision
import zarr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from shapely import box
from shapely.geometry import Polygon
from shapely.ops import unary_union
import openslide
import slideflow as sf
from visual_debias.spatial_pq import SpatialPQCodec
from visual_debias.spatial_pq_collection import SpatialPQCollection
DATA=Path('slideflow-camelyon-data')
RUN=Path('slideflow-pilot-level0')
TRAIN='tumor_091';DEV='tumor_084';TEST=['test_065','test_046']
TILE_PX=256;TILE_UM=128;SEED=20261228;RANKS=(256,512)
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,sort_keys=True),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def size(path):
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()
def unit(x):
    m=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or not np.isfinite(m).all():raise ValueError('nonfinite feature')
    return x/np.maximum(m,1e-12)
def read_polygons(p):
    positive=[];negative=[];groups={}
    for a in ET.parse(p).getroot().findall('.//Annotation'):
        name=a.attrib.get('PartOfGroup','')
        groups[name]=groups.get(name,0)+1
        xy=[(float(c.attrib['X']),float(c.attrib['Y'])) for c in
            sorted(a.findall('.//Coordinate'),key=lambda c:int(c.attrib.get('Order',0)))]
        if len(xy)<3:continue
        poly=Polygon(xy)
        if not poly.is_valid:poly=poly.buffer(0)
        group=name.strip().lower()
        # CAMELYON tumor groups and explicit negative/exclusion polygon holes.
        if group in ('tumor','_0','_1','metastasis','macro','micro'):
            positive.append(poly)
        elif group in ('normal','_2','exclude','exclusion','negative'):
            negative.append(poly)
        else:
            raise ValueError(f'unknown annotation group {name!r}; inspect official annotation convention')
    if not positive:raise ValueError('no positive annotations')
    geom=unary_union(positive)
    if negative:geom=geom.difference(unary_union(negative))
    return geom,groups
def label_grid(slide,valid,p):
    g,groups=read_polygons(p); labels=np.full(valid.shape,-1,np.int8)
    centers=np.full((*valid.shape,2),-1,np.int64)
    top=np.full_like(centers,-1)
    for x,y,gx,gy in slide.coord:
        gx=int(gx);gy=int(gy)
        if not (0<=gy<valid.shape[0] and 0<=gx<valid.shape[1]):continue
        x,y=int(x),int(y);top[gy,gx]=[x,y]
        centers[gy,gx]=[x+slide.full_extract_px//2,y+slide.full_extract_px//2]
    if np.any(centers[valid]<0):raise ValueError('valid feature lacks native coordinate')
    ys,xs=np.where(valid);side=int(slide.full_extract_px)
    for gy,gx in zip(ys,xs):
        x,y=top[gy,gx]
        rect=box(x,y,x+side,y+side)
        frac=g.intersection(rect).area/(side*side) if g.intersects(rect) else 0.
        labels[gy,gx]=1 if frac>=.25 else 0 if frac<=.01 else -1
    return labels,centers,groups
def prepare(names):
    torch.set_num_threads(4)
    extractor=sf.build_feature_extractor('resnet50_imagenet',tile_px=TILE_PX,backend='torch',device='cuda' if torch.cuda.is_available() else 'cpu',mixed_precision=False)
    print('extractor',extractor, 'model',torchvision.models.ResNet50_Weights.DEFAULT.url,flush=True)
    for name in names:
        dest=RUN/'native'/name
        if (dest/'meta.json').exists():continue
        dest.mkdir(parents=True,exist_ok=True)
        with openslide.OpenSlide(str(DATA/(name+'.tif'))) as source:
            mx=float(source.properties['openslide.mpp-x']);my=float(source.properties['openslide.mpp-y'])
            if not 0.1<=mx<=1 or abs(mx-my)>.01:raise ValueError('unexpected MPP')
            odims=source.dimensions
        slide=sf.WSI(str(DATA/(name+'.tif')),tile_px=TILE_PX,tile_um=TILE_UM,roi_method='ignore',verbose=True,mpp=mx,enable_downsample=False)
        print('vendor MPP, OpenSlide dimensions',mx,my,odims,flush=True)
        slide.qc('otsu')
        print('slide',name,slide.dimensions,slide.mpp,slide.grid.shape,slide.estimated_num_tiles,flush=True)
        start=time.perf_counter()
        a=extractor(slide,dtype=np.float32,batch_size=32,num_threads=4,show_progress=True,whitespace_fraction=1.0,grayspace_fraction=1.0)
        sync()
        if a is None:raise ValueError('no slide feature grid')
        assert isinstance(a,np.ma.MaskedArray)
        valid=~np.ma.getmaskarray(a).all(axis=-1)
        if np.any(np.ma.getmaskarray(a)[valid]):raise ValueError('mixed channel masks')
        if int(valid.sum())!=int(slide.estimated_num_tiles):raise RuntimeError(f'incomplete requested tile inventory: {valid.sum()} != {slide.estimated_num_tiles}')
        x=np.asarray(a.filled(0),np.float32)
        if not np.isfinite(x).all() or not valid.any():raise ValueError('bad native feature output')
        label,center,groups=label_grid(slide,valid,DATA/(name+'.xml'))
        assert x.shape[:2]==valid.shape and tuple(valid.shape)==tuple(slide.grid.shape[::-1])
        np.save(dest/'grid.npy',x,allow_pickle=False);np.save(dest/'valid.npy',valid,allow_pickle=False)
        np.save(dest/'center.npy',center,allow_pickle=False);np.save(dest/'label.npy',label,allow_pickle=False)
        # Native default is float16 grid. This is a deliberate local serializer,
        # not a claim that Slideflow provides these on-disk cache backends.
        f16=dest/'fp16-bag';f16.mkdir(exist_ok=True)
        np.save(f16/'values.npy',x[valid].astype(np.float16),allow_pickle=False)
        np.save(f16/'gygx.npy',np.argwhere(valid).astype(np.int32),allow_pickle=False)
        np.save(f16/'center.npy',center[valid],allow_pickle=False)
        g=zarr.open_group(str(dest/'fp16.zarr'),mode='w')
        for key,array,chunks in [('grid',x.astype(np.float16),(4,4,x.shape[-1])),('valid',valid,(4,4)),('center',center,(4,4,2))]:
            za=g.create_array(key,shape=array.shape,dtype=array.dtype,chunks=chunks);za[:]=array
        m={'name':name,'dimensions':list(map(int,slide.dimensions)), 'mpp':float(slide.mpp),
           'native_coord_convention':'grid[y,x], center(x,y) level0','grid_shape':list(x.shape),'valid':int(valid.sum()),
           'excluded':int((~valid).sum()),'label_counts':{str(i):int((label==i).sum()) for i in (-1,0,1)},'groups':groups,
           'full_extract_px':int(slide.full_extract_px),'openslide_mpp_x':mx,'openslide_mpp_y':my,'openslide_dimensions':list(odims),'tile_px':TILE_PX,'tile_um':TILE_UM,
           'requested_qc_tiles':int(slide.estimated_num_tiles),'native_level0':True,'tile_prefilter_disabled':True,'extract_ms':(time.perf_counter()-start)*1000,'image_sha256':sha(DATA/(name+'.tif')),'annotation_sha256':sha(DATA/(name+'.xml')),
           'torch':torch.__version__,'torchvision':torchvision.__version__,'slideflow':sf.__version__,'slideflow_commit':sf.__gitcommit__}
        write(dest/'meta.json',m);write(f16/'shape.json',m)
        print('native prepared',m,flush=True)
def get(name):
    p=RUN/'native'/name
    return tuple(np.load(p/f'{k}.npy',mmap_mode='r',allow_pickle=False) for k in ['grid','valid','center','label'])
def direction(x,valid):
    norm=np.linalg.norm(x,axis=-1).astype(np.float32);d=np.zeros_like(x)
    ok=valid&(norm>1e-12);d[ok]=x[ok]/norm[ok,None];d[~ok,0]=1
    if np.any(valid&(~ok)):raise ValueError('valid zero-norm token')
    norm[~valid]=0
    return d,norm
def fit(rank):
    a,valid,_,_=get(TRAIN);d,n=direction(a,valid)
    # Train-only blocks with >=50% valid tissue; use identical map geometry.
    maps=[]
    for y in range(0,d.shape[0],16):
        for x in range(0,d.shape[1],16):
            v=valid[y:y+16,x:x+16];block=d[y:y+16,x:x+16]
            if v.size and v.mean()>=.5:maps.append(np.asarray(block))
    if not maps:raise ValueError('no training blocks')
    print('training blocks',len(maps),flush=True)
    return SpatialPQCodec.fit(maps,rank=rank,block_size=16,centroids=256,samples_per_map=256,
            iterations=12,seed=SEED,device='cuda' if torch.cuda.is_available() else 'cpu')
def head():
    x,v,_,l=get(TRAIN);ok=v&(l>=0)
    if min(np.bincount(l[ok],minlength=2))<10:raise ValueError('insufficient annotated training tiles')
    a=x[ok];y=l[ok]
    scaler=StandardScaler().fit(a);h=LogisticRegression(random_state=SEED,class_weight='balanced',max_iter=1000,C=1).fit(scaler.transform(a),y)
    return scaler,h
def metric(h,x,y):
    s,m=h
    prob=m.predict_proba(s.transform(x))[:,1]; pred=(prob>=.5).astype(np.int8)
    return {'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'auroc':float(roc_auc_score(y,prob)),'n':len(y),'positive':int(y.sum())},pred
def pack(role,names,rank,codec):
    root=RUN/role/f'rank{rank}';root.mkdir(parents=True,exist_ok=True);tmp=root/'staging';tmp.mkdir(exist_ok=True)
    side=root/'sidecar';side.mkdir(exist_ok=True);items={}
    for name in names:
        a,v,c,l=get(name);d,n=direction(a,v)
        p=tmp/name
        if not p.exists():
            with codec.encode(d,p,device='cuda' if torch.cuda.is_available() else 'cpu'):pass
        items[name]=p
        for k,t in [('norm',n),('valid',v),('center',c)]:
            np.save(side/f'{name}-{k}.npy',t,allow_pickle=False)
        write(side/f'{name}-manifest.json',{'hashes':{k:sha(side/f'{name}-{k}.npy') for k in ('norm','valid','center')},'source_grid':json.loads((RUN/'native'/name/'meta.json').read_text())})
    if not (root/'packed').exists():SpatialPQCollection.pack(items,root/'packed')
    c=SpatialPQCollection.open(root/'packed',verify=True)
    for name in names:
        with c.open_index(name,roi_only=True):pass
    return root
def query_plan():
    x,v,_,l=get(TRAIN);rng=np.random.default_rng(SEED)
    q=[];ql=[]
    for k in (0,1):
        rows=np.argwhere(v&(l==k));rng.shuffle(rows)
        for y,x0 in rows[:16]:
            q.append(x[y,x0]);ql.append(k)
    return unit(np.array(q)),np.array(ql)
def brute(q,g,ij,k):
    score=g@q
    ids=np.lexsort((ij[:,1],ij[:,0],-score))[:k]
    return [tuple(map(int,ij[i])) for i in ids]
def masked_search(idx,q,keep,k=10):
    # Query exact compressed-domain ranking and expand shortlist until k valid
    # items exist. Since each returned prefix is exact, filtered result is exact.
    n=int(np.prod(keep.shape));ask=min(k,n);total=0
    while True:
        r=idx.search(q,k=ask,mode='certified')
        ij=[tuple(map(int,p)) for p in r.coordinates]
        total+=r.read_bytes
        a=[p for p in ij if keep[p]]
        if len(a)>=k or ask==n:return a[:k],total,ask
        ask=min(n,ask*2)
def percentile(x,p):return float(np.percentile(x,p))
def evaluate(role,names,root,h):
    q,ql=query_plan();all_={}
    col=SpatialPQCollection.open(root/'packed',verify=False)
    for name in names:
        start=time.perf_counter();x,v,c,l=get(name);keep=v&(l>=0);labels=np.asarray(l[keep])
        if len(np.unique(labels))<2:raise ValueError('insufficient held-out annotation classes')
        norm=np.load(root/'sidecar'/f'{name}-norm.npy',mmap_mode='r')
        assert np.array_equal(v,np.load(root/'sidecar'/f'{name}-valid.npy')) and np.array_equal(c,np.load(root/'sidecar'/f'{name}-center.npy'))
        with col.open_index(name,roi_only=True) as idx:
            d=idx.decode_roi(0,0,x.shape[0],x.shape[1]);recon=d*norm[...,None]
        full_decode_ms=(time.perf_counter()-start)*1000
        raw,raw_pred=metric(h,x[keep],labels)
        f16,f16_pred=metric(h,x[keep].astype(np.float16).astype(np.float32),labels)
        pq,pq_pred=metric(h,recon[keep],labels)
        pq['pred_agreement']=float(np.mean(pq_pred==raw_pred))
        # Real exact query over valid annotated tiles, independent source queries.
        # All methods see identical candidate mask. Unknown/ambiguous excluded.
        recalls=[];praw=[];pf16=[];ppq=[];parity=[];rt=[];pt=[];req=[];over=[]
        ij=np.argwhere(keep);mat=unit(x[keep]);hf=unit(x[keep].astype(np.float16).astype(np.float32));comp=unit(recon[keep])
        with col.open_index(name) as idx:
            for i,z in enumerate(q):
                t=time.perf_counter();b=brute(z,mat,ij,10);rt.append((time.perf_counter()-t)*1000)
                fp=brute(z,hf,ij,10)
                t=time.perf_counter();a,rb,ask=masked_search(idx,z,keep);pt.append((time.perf_counter()-t)*1000)
                # Brute search reconstructed direction matches compressed ranking except floating tie edge.
                check=brute(z,comp,ij,10)
                parity.append(a==check)
                recalls.append(len(set(a)&set(b))/10); req.append(rb);over.append(ask)
                praw.append(np.mean([l[j]==ql[i] for j in b]))
                pf16.append(np.mean([l[j]==ql[i] for j in fp]))
                ppq.append(np.mean([l[j]==ql[i] for j in a]))
        # Warm ROI slice on the same 4x4 spatial grid, not full slide load.
        ranges=[];rng=np.random.default_rng(SEED);vs=np.argwhere(v);rng.shuffle(vs)
        gs=zarr.open_group(str(RUN/'native'/name/'fp16.zarr'),mode='r')
        geo=(x.shape[0],x.shape[1])
        for y0,x0 in vs[:64]:
            y0=int(y0);x0=int(x0);ranges.append((y0,x0,min(y0+4,geo[0]),min(x0+4,geo[1])))
        timing={'raw_npy':[],'fp16_zarr':[],'spatialpq':[]}
        with col.open_index(name,roi_only=True) as idx:
            for y0,x0,y1,x1 in ranges:
                t=time.perf_counter(); b=np.array(x[y0:y1,x0:x1]);timing['raw_npy'].append((time.perf_counter()-t)*1000)
                t=time.perf_counter();f=gs['grid'][y0:y1,x0:x1].astype(np.float32);timing['fp16_zarr'].append((time.perf_counter()-t)*1000)
                t=time.perf_counter();a=idx.decode_roi(y0,x0,y1,x1)*norm[y0:y1,x0:x1,None];timing['spatialpq'].append((time.perf_counter()-t)*1000)
                assert a.shape==b.shape==f.shape
        meta=json.loads((RUN/'native'/name/'meta.json').read_text())
        all_[name]={'native':raw,'fp16':f16,'spatial':pq,'p10_native':float(np.mean(praw)),
                    'p10_fp16':float(np.mean(pf16)),'p10_spatial':float(np.mean(ppq)),
                    'original_neighbor_r10':float(np.mean(recalls)),'masked_brute_parity':sum(parity),'queries':len(parity),
                    'retrieval_p95_ms_raw':percentile(rt,95),'retrieval_p95_ms_spatial':percentile(pt,95),'suffix_bytes_per_query':float(np.mean(req)),
                    'overfetch_mean_k':float(np.mean(over)),'roi_p95_ms':{k:percentile(vv,95) for k,vv in timing.items()},
                    'full_decode_ms':full_decode_ms,'fp16_sparse_bytes':size(RUN/'native'/name/'fp16-bag'),
                    'fp16_zarr_bytes':size(RUN/'native'/name/'fp16.zarr'),'native_meta':meta}
        print('evaluation',role,name,all_[name],flush=True)
    total=size(root/'packed')+size(root/'sidecar')
    baseline=sum(m['fp16_sparse_bytes'] for m in all_.values())
    ratio=baseline/total
    # Choose the first predeclared rank meeting storage, discrimination,
    # original-neighbor and semantic fidelity, with one usable read advantage.
    gates={n:bool(m['spatial']['balanced_accuracy']>=m['native']['balanced_accuracy']-.01 and m['spatial']['auroc']>=m['native']['auroc']-.02
       and m['original_neighbor_r10']>=.8 and m['p10_spatial']>=m['p10_native']-.01
       and m['roi_p95_ms']['spatialpq']<=1.1*m['roi_p95_ms']['fp16_zarr']) for n,m in all_.items()}
    result={'slides':all_,'actual_spatial_collection_bytes':total,'actual_fp16_sparse_bytes':baseline,'ratio':ratio,
            'gates':gates,'pass':bool(ratio>=2 and all(gates.values()))}
    write(root/'results.json',result);print('gate',result['pass'],'ratio',ratio,'subgates',gates,flush=True);return result
def dev():
    h=head();chosen=None
    for rank in RANKS:
        c=fit(rank);root=pack('dev',[DEV],rank,c)
        m=evaluate('dev',[DEV],root,h)
        if m['pass']:chosen=rank;break
    write(RUN/'dev'/'decision.json',{'rank':chosen,'ranks':RANKS,'test_sealed_until_pass':True})
def test():
    rank=json.loads((RUN/'dev'/'decision.json').read_text())['rank']
    if rank is None:raise RuntimeError('dev failed; leave testing slides sealed')
    c=fit(rank);root=pack('test',TEST,rank,c);evaluate('test',TEST,root,head())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare-train','prepare-dev','dev','prepare-test','test'])
    a=p.parse_args().stage
    if a=='prepare-train':prepare([TRAIN])
    elif a=='prepare-dev':prepare([DEV])
    elif a=='prepare-test':
        if json.loads((RUN/'dev'/'decision.json').read_text())['rank'] is None:raise RuntimeError('dev failed')
        prepare(TEST)
    elif a=='dev':dev()
    else:test()
