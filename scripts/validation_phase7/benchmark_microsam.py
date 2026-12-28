"""Phase 7: evaluate μSAM v1 native tiled cache, FP16 and SpatialPQ.
Data and checkpoints are intentionally not packaged.
"""
from __future__ import annotations
import argparse, hashlib, json, time, os, math
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt
import torch, zarr, xxhash
import micro_sam
from micro_sam import util, prompt_based_segmentation as prompts
from visual_debias.spatial_pq import SpatialPQCodec
from visual_debias.spatial_pq_collection import SpatialPQCollection

TILE=(512,512); HALO=(128,128)
RANKS=(128,192,256)
SEED=20261228
DATA=Path("organoid")
RUN=Path("sam1-meta-phase7")
MODEL=Path("sam_vit_b_01ec64.pth")
MODEL_XXH128="6923c33df3637b6a922d7682bfc9a86b"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def write_json(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2,sort_keys=True),encoding='utf-8')
def size(p):return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
def synchronize():
    if torch.cuda.is_available():torch.cuda.synchronize()
def pair_list(role):
    if role=='dev':
        return [(p.stem,p,DATA/'consensus_labels'/'split1'/p.name)
            for p in sorted((DATA/'images'/'split1').glob('*.tif'))]
    ims=sorted((DATA/'test_split'/'images').glob('*.tif'))
    assert len(ims)==15, f"expected 15 external test frames, got {len(ims)}"
    return [(p.stem,p,DATA/'test_split'/'masks'/p.name) for p in ims]
def get_predictor():
    with MODEL.open('rb') as f:
        h=xxhash.xxh128()
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    assert h.hexdigest()==MODEL_XXH128,(h.hexdigest(),MODEL_XXH128)
    torch.set_num_threads(4)
    return util.get_sam_model(model_type='vit_b',checkpoint_path=MODEL,
        device='cuda' if torch.cuda.is_available() else 'cpu')
def native_path(role,name):return RUN/role/'native'/f'{name}.zarr'
def native_group(role,name):return zarr.open_group(str(native_path(role,name)),mode='r')
def imp(group):return dict(features=group,input_size=None,original_size=None)
def as_hwc(x):return np.asarray(x[0]).transpose(1,2,0).astype(np.float32)
def as_bchw(x):return np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)
def unit_norm(x):
    norms=np.linalg.norm(x,axis=-1).astype(np.float32)
    a=np.zeros_like(x)
    nz=norms>1e-12; a[nz]=x[nz]/norms[nz,None]
    # SpatialPQ rejects zero norms; sentinel restored by exact magnitude=0.
    if np.any((~nz)&(norms!=0)):raise RuntimeError("nonzero near-zero token")
    a[~nz,0]=1
    return a,norms
def iou(a,b):
    union=np.logical_or(a,b).sum();return float(np.logical_and(a,b).sum()/union) if union else 1.
def make_trace(mask):
    # Uses the annotation solely to choose click targets; no fitting to test outcomes.
    # Stable categories selected independently of any model output.
    objects=[]
    for iid in np.unique(mask):
        if not iid: continue
        yy,xx=np.where(mask==iid)
        if len(yy)<5:continue
        y0,y1,x0,x1=int(yy.min()),int(yy.max()+1),int(xx.min()),int(xx.max()+1)
        m=mask[y0:y1,x0:x1]==iid
        d=distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
        iy,ix=np.unravel_index(np.argmax(d),d.shape)
        objects.append(dict(id=int(iid),area=int(m.sum()),thin=float(d.max()),
                       point=[int(y0+iy),int(x0+ix)],bbox=[y0,y1,x0,x1]))
    seen=set();trace=[]
    def add(obj,category,point=None,pair=None):
        point=obj['point'] if point is None else point
        key=(obj['id'],tuple(point))
        if key in seen:return
        seen.add(key);trace.append(dict(id=obj['id'],area=obj['area'],thin=obj['thin'],
            kind=category,point=point,pair=pair))
    for o in sorted(objects,key=lambda o:(o['area'],o['id']))[:5]:add(o,'small')
    for o in sorted(objects,key=lambda o:(o['thin'],o['id']))[:5]:add(o,'thin')
    for o in sorted(objects,key=lambda o:(-o['area'],o['id']))[:5]:add(o,'large')
    # Same object on two sides of a tile seam; both prompts lie inside the target.
    count=0
    for o in sorted(objects,key=lambda o:o['id']):
        yy,xx=np.where(mask==o['id'])
        success=False
        for axis,arr,other in ((0,yy,xx),(1,xx,yy)):
            for seam in range(TILE[axis],mask.shape[axis],TILE[axis]):
                lo=np.flatnonzero((arr>=seam-48)&(arr<seam)); hi=np.flatnonzero((arr>=seam)&(arr<seam+48))
                if len(lo)<4 or len(hi)<4:continue
                # A deterministic median-position representative in each side.
                a=lo[len(lo)//2];b=hi[len(hi)//2]
                p0=[int(yy[a]),int(xx[a])];p1=[int(yy[b]),int(xx[b])]
                if (o['id'],tuple(p0)) in seen or (o['id'],tuple(p1)) in seen:continue
                add(o,'seam-first',p0,f'{o["id"]}-{axis}-{seam}')
                add(o,'seam-next',p1,f'{o["id"]}-{axis}-{seam}')
                success=True; count+=1;break
            if success:break
        if count>=4:break
    # Random order of remaining clicks; avoids only tight same-tile locality.
    rng=np.random.default_rng(SEED)
    for idx in rng.permutation(len(objects))[:10]:add(objects[idx],'mixed')
    return trace
def prepare(role):
    pairs=pair_list(role);predictor=get_predictor()
    report={}
    for name,path,maskpath in pairs:
        assert maskpath.exists()
        img=tifffile.imread(path);mask=tifffile.imread(maskpath)
        assert img.shape[:2]==mask.shape
        dest=native_path(role,name);dest.parent.mkdir(parents=True,exist_ok=True)
        tp=RUN/role/'traces'/f'{name}.json'
        if not tp.exists():write_json(tp,make_trace(mask))
        start=time.perf_counter()
        em=util.precompute_image_embeddings(predictor,img,save_path=str(dest),
              ndim=2,tile_shape=TILE,halo=HALO,verbose=False,mask=None)
        synchronize();ms=(time.perf_counter()-start)*1000
        g=native_group(role,name);f=g['features']
        ids=sorted(f.array_keys(),key=int);expected=math.ceil(img.shape[0]/TILE[0])*math.ceil(img.shape[1]/TILE[1])
        assert len(ids)==expected and set(ids)=={str(i) for i in range(expected)}
        report[name]={'shape':list(img.shape),'tiles':len(ids),'bytes':size(dest),'prepare_or_reopen_ms':ms,
               'image_sha256':sha(path),'mask_sha256':sha(maskpath),'trace_count':len(json.loads(tp.read_text()))}
        print('native',role,name,report[name],flush=True)
    write_json(RUN/role/'native_report.json',report)

class TileView:
    ndim=4
    def __init__(self,attrs,load): self.attrs=attrs;self.load=load
    def __getitem__(self,index):return self.load()[index]
class FeatureView:
    def __init__(self,attrs,tiles):self.attrs=attrs;self.tiles=tiles
    def __getitem__(self,key):return self.tiles[str(key)]
def attrd(x):return dict(x.attrs)
def wrapped(group,arm):
    return imp(FeatureView(attrd(group),{k:TileView(attrd(group[k]),lambda k=k:arm(group[k][:]))
                    for k in group.array_keys()}))
def create_fp16(role,names):
    for name in names:
        src=native_group(role,name);dest=RUN/role/'fp16'/f'{name}.zarr';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():continue
        g=zarr.open_group(str(dest),mode='w');g.attrs.update(attrd(src))
        f=g.create_group('features');f.attrs.update(attrd(src['features']))
        for k in src['features'].array_keys():
            old=src['features'][k];new=util._create_dataset_with_data(f,k,old[:].astype(np.float16),chunks=old.chunks)
            new.attrs.update(attrd(old))
def fit_codec(rank):
    train=['im0','im1']
    maps=[unit_norm(as_hwc(native_group('dev',n)['features'][k][:]))[0]
        for n in train for k in native_group('dev',n)['features'].array_keys()]
    return SpatialPQCodec.fit(maps,rank=rank,block_size=16,centroids=256,
          samples_per_map=3500,iterations=12,seed=SEED,device='cuda' if torch.cuda.is_available() else 'cpu')
def build_collection(role,names,rank,codec,root):
    stage=root/'staging'; packed=root/'packed';side=root/'sidecar'
    if packed.exists() and (root/'spatial.json').exists():return
    root.mkdir(parents=True,exist_ok=True);stage.mkdir(exist_ok=True);side.mkdir(exist_ok=True)
    meta={};items={}
    for name in names:
        g=native_group(role,name);f=g['features'];meta[name]={'attrs':attrd(f),'root_attrs':attrd(g),'tiles':{}}
        for k in sorted(f.array_keys(),key=int):
            n=f'{name}--{k}';x=as_hwc(f[k][:]);direction,norm=unit_norm(x)
            dest=stage/n
            if not dest.exists():
                with codec.encode(direction,dest,device='cuda' if torch.cuda.is_available() else 'cpu'):pass
            normfile=side/f'{n}.npy'
            if not normfile.exists():np.save(normfile,norm,allow_pickle=False)
            meta[name]['tiles'][k]={'attrs':attrd(f[k]),'scene':n,'norm_sha256':sha(normfile)}
            items[n]=dest
        print('encoded',role,rank,name,flush=True)
    if not packed.exists():SpatialPQCollection.pack(items,packed)
    write_json(root/'spatial.json',{'rank':rank,'data':meta})
    # All packed and norm component bytes must be validated once, and charged.
    col=SpatialPQCollection.open(packed,verify=True)
    for n in items:
        with col.open_index(n,roi_only=True):pass
def spatial_reader(root,name,verify=False):
    meta=json.loads((root/'spatial.json').read_text())['data'][name]
    col=SpatialPQCollection.open(root/'packed',verify=verify)
    tiles={}
    for k,m in meta['tiles'].items():
        def read(m=m):
            normfile=root/'sidecar'/f'{m["scene"]}.npy'
            if verify and sha(normfile)!=m['norm_sha256']:raise ValueError('norm digest')
            with col.open_index(m['scene'],roi_only=True) as idx:
                h,w,c=idx.shape;d=idx.decode_roi(0,0,h,w)
            return as_bchw(d*np.load(normfile,allow_pickle=False)[...,None])
        tiles[k]=TileView(m['attrs'],read)
    return imp(FeatureView(meta['attrs'],tiles))
def open_arm(role,name,arm,root=None,verify=False):
    if arm=='native':return imp(native_group(role,name)['features'])
    if arm=='fp16':
        g=zarr.open_group(str(RUN/role/'fp16'/f'{name}.zarr'),mode='r')['features']
        return wrapped(g,lambda x:x.astype(np.float32))
    if arm=='direction':
        def rt(x):
            d,m=unit_norm(as_hwc(x));return as_bchw(d*m[...,None])
        return wrapped(native_group(role,name)['features'],rt)
    if arm=='spatial':return spatial_reader(root,name,verify=verify)
    raise ValueError(arm)
def replay(predictor,role,name,arm,trace,root=None,repeat=2):
    # Include first reopening and first tile read separately; repeated sparse click latency measured after opening.
    times=[];outputs=[];scores=[];first=[]
    for rep in range(repeat):
        synchronize();start=time.perf_counter()
        em=open_arm(role,name,arm,root,verify=False)
        for pos,q in enumerate(trace):
            synchronize();t=time.perf_counter()
            mask,sc,_=prompts.segment_from_points(predictor,np.array([q['point']]),np.array([1]),
                                      image_embeddings=em,return_all=True)
            synchronize();ms=(time.perf_counter()-t)*1000
            times.append(ms)
            if pos==0:first.append((time.perf_counter()-start)*1000)
            if rep==0:outputs.append(np.asarray(mask[0],dtype=bool));scores.append(int(np.argmax(sc)))
    return outputs,scores,times,first
def eval_arms(role,names,root=None,arms=('native','direction','fp16','spatial')):
    predictor=get_predictor();all_rows=[];all_times={a:[] for a in arms};all_first={a:[] for a in arms}
    for name in names:
        trace=json.loads((RUN/role/'traces'/f'{name}.json').read_text())
        if not trace:continue
        result={}
        for a in arms:
            m,s,t,f=replay(predictor,role,name,a,trace,root)
            result[a]=(m,s);all_times[a]+=t;all_first[a]+=f
        for i,q in enumerate(trace):
            ref,score=result['native']; r=dict(image=name,**q,native_area=int(ref[i].sum()))
            for a,(ms,sc) in result.items():
                if a=='native':continue
                r[a]={'iou':iou(ref[i],ms[i]),'area':int(ms[i].sum()),'candidate_change':score[i]!=sc[i],
                       'disappeared':bool(ref[i].any() and not ms[i].any())}
            all_rows.append(r)
        print('evaluated',role,name,len(trace),flush=True)
    stats={}
    for a in arms:
        stats[a]={'p50_ms':float(np.median(all_times[a])),'p95_ms':float(np.percentile(all_times[a],95)),
                   'first_p50_ms':float(np.median(all_first[a])),'n_clicks':len(all_times[a])}
        if a=='native':continue
        nonempty=[r[a]['iou'] for r in all_rows if r['native_area']>0]
        stats[a].update(median_iou=float(np.median(nonempty)),p05_iou=float(np.percentile(nonempty,5)),min_iou=min(nonempty),
                        disappeared=sum(r[a]['disappeared'] for r in all_rows),
                        candidate_changes=sum(r[a]['candidate_change'] for r in all_rows),
                        n_nonempty=len(nonempty),by_kind={})
        for kind in sorted(set(r['kind'] for r in all_rows)):
            x=[r[a]['iou'] for r in all_rows if r['kind']==kind and r['native_area']>0]
            if x:stats[a]['by_kind'][kind]={'n':len(x),'median_iou':float(np.median(x)),'min_iou':min(x)}
    stats['native']['bytes']=sum(size(native_path(role,n)) for n in names)
    if 'fp16' in stats:stats['fp16']['bytes']=sum(size(RUN/role/'fp16'/f'{n}.zarr') for n in names)
    if 'spatial' in stats:
        stats['spatial']['bytes']=size(root/'packed')+size(root/'sidecar')+(root/'spatial.json').stat().st_size
        a=stats['spatial'];n=stats['native']
        a['ratio']=n['bytes']/a['bytes']
        a['gate']=bool(a['ratio']>=2 and a['p95_ms']<=1.1*n['p95_ms'] and a['median_iou']>=.99 and a['disappeared']==0)
    return {'stats':stats,'rows':all_rows,'version':{'micro_sam':micro_sam.__version__,'torch':torch.__version__,'zarr':zarr.__version__,'numpy':np.__version__},'tile':TILE,'halo':HALO,'model_sha256':sha(MODEL)}
def dev():
    names=['im2'];create_fp16('dev',names)
    # Native/FP16 unquantized direction + norm gate first. Do not touch held-out test.
    sanity=eval_arms('dev',names,arms=('native','direction','fp16'))
    write_json(RUN/'dev'/'sanity.json',sanity);print('sanity',sanity['stats'],flush=True)
    if sanity['stats']['direction']['median_iou']<.9999 or sanity['stats']['direction']['disappeared']:
        raise RuntimeError("raw magnitude reconstruction gate failed")
    selected=None
    for rank in RANKS:
        root=RUN/'dev'/f'rank{rank}';codec=fit_codec(rank);build_collection('dev',names,rank,codec,root)
        a=eval_arms('dev',names,root);write_json(root/'results.json',a);print('dev',rank,a['stats'],flush=True)
        if a['stats']['spatial']['gate']:
            selected=rank;break
    write_json(RUN/'dev'/'decision.json',{'selected_rank':selected,'ranks':RANKS,'selection':'first passing predeclared dev gates'})
def test():
    decision=json.loads((RUN/'dev'/'decision.json').read_text());rank=decision['selected_rank']
    if rank is None:raise RuntimeError("no dev profile met gates; do not unlock test")
    names=[p[0] for p in pair_list('test')]
    create_fp16('test',names);root=RUN/'test'/f'rank{rank}';codec=fit_codec(rank)
    build_collection('test',names,rank,codec,root)
    a=eval_arms('test',names,root);write_json(root/'results.json',a);print('test',a['stats'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare-dev','dev','prepare-test','test'])
    a=p.parse_args().stage
    if a.startswith('prepare'):prepare(a.split('-')[1])
    elif a=='dev':dev()
    else:test()
