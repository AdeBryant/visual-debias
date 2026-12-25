"""Reusable, model-agnostic overlap-calibrated position fields.

Inputs are aligned patch embeddings, not raw image registration. Coordinates
are integer token grid origins in one known canvas. No target labels.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from itertools import product
import numpy as np
from .projection import unit_rows
from .tile_consistency import overlap_indices,fit_weighted_tile_field,tile_weights

SCHEMA=1

def _shape(x,n,name):
    if len(x)!=n or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) for v in x):
        raise ValueError(f"{name} must have {n} integer dimensions")
    return tuple(map(int,x))

@dataclass(frozen=True)
class FeatureScene:
    scene_id:str
    canvas_shape:tuple[int,int]
    tile_shape:tuple[int,int]
    tiles:dict[tuple[int,int],np.ndarray]
    valid:np.ndarray|None=None

    def validated(self):
        if not isinstance(self.scene_id,str) or not self.scene_id.strip():raise ValueError("Scene ID is required")
        H,W=_shape(self.canvas_shape,2,"canvas");h,w=_shape(self.tile_shape,2,"tile")
        if min(H,W,h,w)<1 or h>H or w>W or not self.tiles:raise ValueError("Invalid scene shapes or empty tiles")
        mask=np.ones((H,W),bool) if self.valid is None else np.asarray(self.valid)
        if mask.shape!=(H,W) or mask.dtype!=np.bool_:raise ValueError("Valid mask must be boolean canvas grid")
        result={};channels=None
        for origin,raw in self.tiles.items():
            y,x=_shape(origin,2,"origin")
            if y<0 or x<0 or y+h>H or x+w>W:raise ValueError("Tile outside canvas")
            z=np.asarray(raw)
            if z.ndim==3 and z.shape[:2]==(h,w):z=z.reshape(h*w,z.shape[-1])
            if z.ndim!=2 or z.shape[0]!=h*w or z.shape[1]<2:raise ValueError("Incorrect tile feature shape")
            if channels is None:channels=z.shape[1]
            if z.shape[1]!=channels:raise ValueError("Inconsistent feature channels")
            if (y,x) in result:raise ValueError("Duplicate tile origin")
            # Masked invalid tokens are never calibrated; represent them as zero.
            local=mask[y:y+h,x:x+w].ravel()
            if not np.isfinite(z[local]).all():raise ValueError("Nonfinite valid features")
            q=np.zeros(z.shape,dtype=np.float64)
            if local.any():q[local]=unit_rows(z[local],min_norm=1e-8)
            result[(y,x)]=q
        return FeatureScene(self.scene_id,(H,W),(h,w),result,mask)

def neighboring_pairs(origins,tile_shape):
    """Visit only neighboring origin buckets, no all-pairs enumeration."""
    h,w=tile_shape;coords=sorted(origins);buckets={}
    for o in coords:buckets.setdefault((o[0]//h,o[1]//w),[]).append(o)
    for a in coords:
        y,x=a;key=(y//h,x//w)
        for dy,dx in product((-1,0,1),repeat=2):
            for b in buckets.get((key[0]+dy,key[1]+dx),()):
                if a<b and abs(y-b[0])<h and abs(x-b[1])<w:yield a,b

@dataclass(frozen=True)
class PositionField:
    vectors:np.ndarray
    tile_shape:tuple[int,int]
    encoder_id:str
    calibration_ids:tuple[str,...]
    stats:dict

    def __post_init__(self):
        if not isinstance(self.encoder_id,str) or not self.encoder_id.strip():raise ValueError("Encoder ID is required")
        h,w=_shape(self.tile_shape,2,"tile");v=np.asarray(self.vectors,float)
        if min(h,w)<1 or v.ndim!=2 or v.shape[0]!=h*w or v.shape[1]<2 or not np.isfinite(v).all():
            raise ValueError("Invalid field dimensions")
        if not self.calibration_ids or any(not isinstance(s,str) or not s.strip() for s in self.calibration_ids) or len(set(self.calibration_ids))!=len(self.calibration_ids):
            raise ValueError("Invalid calibration scene IDs")
        v=v.copy();v.setflags(write=False);object.__setattr__(self,"vectors",v)
        object.__setattr__(self,"tile_shape",(h,w));object.__setattr__(self,"calibration_ids",tuple(self.calibration_ids))

    def apply(self,features,*,encoder_id,strength=1.,valid=None):
        if encoder_id!=self.encoder_id:raise ValueError("Encoder identity mismatch; recalibrate for this encoder/preprocessing")
        if not np.isfinite(strength) or not 0<=strength<=1:raise ValueError("Strength must be in [0,1]")
        x=np.asarray(features);original=x.shape
        if x.ndim==3 and x.shape[:2]==self.tile_shape:x=x.reshape(len(self.vectors),x.shape[-1])
        if x.shape!=self.vectors.shape:raise ValueError("Field and feature shape mismatch")
        mask=np.ones(len(x),bool) if valid is None else np.asarray(valid)
        if mask.shape==self.tile_shape:mask=mask.ravel()
        if mask.dtype!=np.bool_ or mask.shape!=(len(x),):raise ValueError("Invalid tile mask")
        res=np.zeros(x.shape,dtype=np.float64)
        if mask.any():
            y=unit_rows(x[mask],min_norm=1e-8)-strength*self.vectors[mask]
            res[mask]=unit_rows(y,min_norm=1e-8)
        return res.reshape(original)

    def save(self,path):
        meta={"schema":SCHEMA,"encoder_id":self.encoder_id,"tile_shape":self.tile_shape,
              "calibration_ids":self.calibration_ids,"stats":self.stats}
        # Exclusive creation: never replace an experiment or field silently.
        with Path(path).open("xb") as f:np.savez_compressed(f,vectors=self.vectors,metadata=np.array(json.dumps(meta,allow_nan=False)))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!={"vectors","metadata"}:raise ValueError("Unexpected field archive members")
            meta=json.loads(str(z["metadata"].item()))
            if meta.get("schema")!=SCHEMA:raise ValueError("Unsupported field schema")
            v=z["vectors"]
        return cls(v,tuple(meta["tile_shape"]),meta["encoder_id"],tuple(meta["calibration_ids"]),meta["stats"])

class TileCalibrator:
    """Streaming by scene; accumulate matched position differences across overlaps."""
    def __init__(self,encoder_id,tile_shape):
        if not isinstance(encoder_id,str) or not encoder_id.strip():raise ValueError("Encoder ID required")
        self.encoder_id=encoder_id;self.tile_shape=_shape(tile_shape,2,"tile")
        if min(self.tile_shape)<1:raise ValueError("Invalid tile shape")
        self._edges={};self._ids=[];self._channels=None;self._pairs=0

    def add(self,scene):
        s=scene.validated()
        if s.tile_shape!=self.tile_shape or s.scene_id in self._ids:raise ValueError("Shape mismatch or duplicate calibration scene")
        C=next(iter(s.tiles.values())).shape[1]
        if self._channels is not None and C!=self._channels:raise ValueError("Channel mismatch")
        self._channels=C;local={}
        H,W=s.canvas_shape
        for oa,ob in neighboring_pairs(s.tiles,s.tile_shape):
            a,b,p=overlap_indices(oa,ob,s.tile_shape,s.canvas_shape)
            use=s.valid.ravel()[p]
            if not use.any():continue
            key=(ob[0]-oa[0],ob[1]-oa[1])
            if key not in local:local[key]=[a,b,np.zeros((len(a),C)),np.zeros(len(a))]
            aa,bb,ss,nn=local[key]
            if not np.array_equal(a,aa) or not np.array_equal(b,bb):raise ArithmeticError("Inconsistent relative overlap relation")
            ss[use]+=s.tiles[ob][b[use]]-s.tiles[oa][a[use]];nn[use]+=1
            self._pairs+=1
        if not local:raise ValueError("No valid overlapping patches in calibration scene")
        for key,(a,b,ss,nn) in local.items():
            if key not in self._edges:self._edges[key]=[a,b,ss,nn]
            else:self._edges[key][2]+=ss;self._edges[key][3]+=nn
        self._ids.append(s.scene_id)

    def fit(self):
        if not self._edges:raise ValueError("No overlapping calibration data")
        src=[];dst=[];d=[];w=[]
        for a,b,s,n in self._edges.values():
            use=n>0;src.append(a[use]);dst.append(b[use]);d.append(s[use]/n[use,None]);w.append(n[use])
        v,st=fit_weighted_tile_field(int(np.prod(self.tile_shape)),np.concatenate(src),np.concatenate(dst),np.concatenate(d),np.concatenate(w))
        st={**st,"matched_observations":int(sum(np.sum(n) for n in w)),"overlap_pairs":self._pairs,
            "field_rms":float(np.sqrt(np.mean(np.sum(v*v,axis=1))))}
        return PositionField(v,self.tile_shape,self.encoder_id,tuple(self._ids),st)

def apply_scene(scene,field,*,encoder_id,strength=1.):
    s=scene.validated()
    if s.tile_shape!=field.tile_shape:raise ValueError("Tile shape mismatch")
    h,w=s.tile_shape
    tiles={k:field.apply(v,encoder_id=encoder_id,strength=strength,valid=s.valid[k[0]:k[0]+h,k[1]:k[1]+w])
           for k,v in s.tiles.items()}
    return FeatureScene(s.scene_id,s.canvas_shape,s.tile_shape,tiles,s.valid)

def audit_scene(scene,field,*,encoder_id,strength=1.,allow_calibration_scene=False,retrieval_queries=0):
    s=scene.validated()
    if s.scene_id in field.calibration_ids and not allow_calibration_scene:
        raise ValueError("Calibration scene is not independent; explicitly allow training audit")
    if isinstance(retrieval_queries,bool) or not isinstance(retrieval_queries,int) or retrieval_queries<0:raise ValueError("Invalid retrieval query budget")
    t=apply_scene(s,field,encoder_id=encoder_id,strength=strength)
    raw_sum=0.;corrected_sum=0.;n=0;pairs=0;retrieval_n=0;hits={"raw":0,"corrected":0};near={"raw":0,"corrected":0}
    h,w=s.tile_shape;grid=np.stack(np.divmod(np.arange(h*w),w),1)
    for oa,ob in neighboring_pairs(s.tiles,s.tile_shape):
        a,b,p=overlap_indices(oa,ob,s.tile_shape,s.canvas_shape);ok=s.valid.ravel()[p]
        if not ok.any():continue
        a,b=a[ok],b[ok]
        raw_sum+=float(np.sum(1-np.clip(np.einsum("ij,ij->i",s.tiles[oa][a],s.tiles[ob][b]),-1.,1.)))
        corrected_sum+=float(np.sum(1-np.clip(np.einsum("ij,ij->i",t.tiles[oa][a],t.tiles[ob][b]),-1.,1.)))
        if retrieval_queries:
            pick=np.linspace(0,len(a)-1,min(retrieval_queries,len(a)),dtype=int)
            for src,dst,aa,bb in ((oa,ob,a,b),(ob,oa,b,a)):
                candidates=np.flatnonzero(s.valid[dst[0]:dst[0]+h,dst[1]:dst[1]+w].ravel())
                for tag,scene0 in (("raw",s),("corrected",t)):
                    pred=candidates[(scene0.tiles[src][aa[pick]]@scene0.tiles[dst][candidates].T).argmax(1)]
                    hits[tag]+=int((pred==bb[pick]).sum());near[tag]+=int((np.linalg.norm(grid[pred]-grid[bb[pick]],axis=1)<=1.).sum())
                retrieval_n+=len(pick)
        n+=len(a);pairs+=1
    result={"scene_id":s.scene_id,"observations":n,"overlap_pairs":pairs,
            "calibration_scene":s.scene_id in field.calibration_ids,
            "raw_cosine_drift":raw_sum/n if n else None,
            "corrected_cosine_drift":corrected_sum/n if n else None}
    if retrieval_queries:
        result["retrieval"]={"n":retrieval_n,**{k:{"exact":hits[k]/retrieval_n if retrieval_n else None,"near1":near[k]/retrieval_n if retrieval_n else None} for k in hits}}
    return result

def mosaic_scene(scene,*,taper=False):
    """Mask-aware stitching. Uncovered outputs are zero, with explicit false mask."""
    s=scene.validated();H,W=s.canvas_shape;h,w=s.tile_shape;C=next(iter(s.tiles.values())).shape[1]
    values=np.zeros((H,W,C));weight=np.zeros((H,W))
    tw=tile_weights(s.tile_shape,taper)
    for (y,x),v in s.tiles.items():
        ww=tw*s.valid[y:y+h,x:x+w]
        values[y:y+h,x:x+w]+=v.reshape(h,w,C)*ww[:,:,None];weight[y:y+h,x:x+w]+=ww
    covered=weight>0
    out=np.zeros((H,W,C))
    if covered.any():out[covered]=unit_rows(values[covered]/weight[covered,None],min_norm=1e-8)
    return out,covered
