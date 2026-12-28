"""Experimental raw-feature row codec, Phase 8. Internal prototype; not public API."""
from pathlib import Path
import json,time
import numpy as np
G=64
PROFILES=("int8","int4","residual4","adaptive")
def qencode(x,bits,residual=False):
    assert x.ndim==2 and x.shape[1]%G==0
    z=x.reshape(len(x),-1,G)
    lo=z.min(-1).astype(np.float16)
    scale=((z.max(-1)-lo.astype(np.float32))/((1<<bits)-1)).astype(np.float16)
    # Underflow or constant: quantization still reconstructs rounded minimum.
    scale=np.maximum(scale,np.float16(2**-24))
    v=np.rint((z-lo[:,:,None].astype(np.float32))/scale[:,:,None].astype(np.float32)).clip(0,(1<<bits)-1).astype(np.uint8)
    r={"lo":lo,"scale":scale,"codes":v if bits==8 else (v[...,::2]|(v[...,1::2]<<4))}
    if residual:
        rec=qdecode(r,bits)
        err=np.abs(x-rec).reshape(z.shape)
        ii=np.argpartition(err,-2,axis=-1)[...,-2:].astype(np.uint8)
        r["over_idx"]=ii
        r["over_value"]=np.take_along_axis(z,ii,axis=-1).astype(np.float16)
    return r
def qdecode(a,bits):
    v=a["codes"]
    if bits==4:
        expanded=np.empty(v.shape[:-1]+(v.shape[-1]*2,),np.uint8)
        expanded[...,::2]=v&15;expanded[...,1::2]=v>>4;v=expanded
    z=v.astype(np.float32)*a["scale"].astype(np.float32)[...,None]+a["lo"].astype(np.float32)[...,None]
    if "over_idx" in a:
        np.put_along_axis(z,a["over_idx"],a["over_value"].astype(np.float32),axis=-1)
    return z.reshape(len(v), -1)
def rel(x,r):
    return np.linalg.norm(r-x,axis=1)/np.maximum(np.linalg.norm(x,axis=1),1e-12)
def bytes_dir(p):return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
def save(path, arr):
    np.save(path,arr,allow_pickle=False)
def pack(root,grid,valid=None,centers=None,profile="adaptive",attrs=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if profile not in PROFILES:raise ValueError(profile)
    h,w,c=grid.shape
    if c%G or not np.isfinite(grid).all():raise ValueError("bad input")
    dense=valid is None
    valid=np.ones((h,w),bool) if dense else np.asarray(valid,bool)
    x=np.ascontiguousarray(grid[valid],dtype=np.float32)
    if not len(x):raise ValueError("all invalid")
    # map = coordinate -> logical valid row. Invalid is -1, not a fabricated token.
    if not dense:
        m=np.full((h,w),-1,np.int32);m[valid]=np.arange(len(x),dtype=np.int32);save(root/"rowmap.npy",m)
    if centers is not None:save(root/"centers.npy",np.asarray(centers[valid]))
    methods=["int8"] if profile=="int8" else ["int4"] if profile=="int4" else ["residual4"] if profile=="residual4" else ["residual4","int8","fp16"]
    rem=np.arange(len(x));mode=np.full(len(x),-1,np.int8);offset=np.full(len(x),-1,np.int32);stats={}
    for i,m in enumerate(methods):
        if not len(rem):break
        sample=x[rem]
        if m=="fp16":
            a={"values":sample.astype(np.float16)};rec=a["values"].astype(np.float32)
        else:
            b=8 if m=="int8" else 4;a=qencode(sample,b,m=="residual4");rec=qdecode(a,b)
        error=rel(sample,rec)
        good=error<=.04 if i<len(methods)-1 else np.ones(len(rem),bool)
        selected=rem[good]
        if len(selected):
            dest=root/m;dest.mkdir(exist_ok=True)
            for k,z in a.items():save(dest/(k+".npy"),z[good])
            mode[selected]=i;offset[selected]=np.arange(len(selected),dtype=np.int32)
            stats[m]={"rows":len(selected),"p95_rel_l2":float(np.percentile(error[good],95))}
        rem=rem[~good]
    if len(rem) or np.any(mode<0):raise AssertionError("unassigned rows")
    if len(methods)>1:save(root/"mode.npy",mode);save(root/"offset.npy",offset)
    meta={"profile":profile,"shape":[h,w,c],"method_order":methods,"dense":dense,"valid":int(valid.sum()),"attrs":attrs,"stats":stats,"group":G,"error_threshold":.04 if profile=="adaptive" else None}
    (root/"manifest.json").write_text(json.dumps(meta,sort_keys=True),encoding="utf-8")
    return meta
class Reader:
    def __init__(self,p):
        self.p=Path(p);self.m=json.loads((self.p/"manifest.json").read_text(encoding="utf-8"));self.shape=tuple(self.m["shape"]);self.methods=self.m["method_order"]
        def load(f):return np.load(f,mmap_mode="r",allow_pickle=False)
        self.rowmap=None if self.m["dense"] else load(self.p/"rowmap.npy")
        self.mode=load(self.p/"mode.npy") if len(self.methods)>1 else None
        self.offset=load(self.p/"offset.npy") if len(self.methods)>1 else None
        self.arrays={i:{f.stem:load(f) for f in (self.p/n).glob("*.npy")} for i,n in enumerate(self.methods) if (self.p/n).exists()}
    def rows(self,ids):
        ids=np.asarray(ids,np.int64).reshape(-1)
        if ((ids<0)|(ids>=self.m["valid"])).any():raise IndexError("bad row id")
        if not len(ids):return np.empty((0,self.shape[-1]),np.float32)
        if self.mode is None:return self._decode(0,ids)
        out=np.empty((len(ids),self.shape[-1]),np.float32)
        modes=self.mode[ids];off=self.offset[ids]
        for i in np.unique(modes):
            k=modes==i;out[k]=self._decode(int(i),off[k])
        return out
    def _decode(self,i,ix):
        a={k:v[ix] for k,v in self.arrays[i].items()}
        return a["values"].astype(np.float32) if self.methods[i]=="fp16" else qdecode(a,8 if self.methods[i]=="int8" else 4)
    def roi(self,y0,x0,y1,x1):
        h,w,c=self.shape
        if not (0<=y0<=y1<=h and 0<=x0<=x1<=w):raise IndexError("bad ROI")
        ids=(np.arange(y0,y1,dtype=np.int64)[:,None]*w+np.arange(x0,x1)[None,:]) if self.rowmap is None else self.rowmap[y0:y1,x0:x1]
        ids=ids.flatten()
        out=np.zeros((len(ids),c),np.float32);ok=ids>=0
        out[ok]=self.rows(ids[ok])
        return out.reshape(y1-y0,x1-x0,c)


