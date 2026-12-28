"""Immutable, randomly addressable raw visual features (group-affine INT4/8).

Unlike SpatialPQ, this representation does not normalize vectors. Compression is
lossy; select precision on independent downstream calibration, not test labels.
The store supports sparse native grids, raw magnitude, exact mask and coordinates.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import operator
import os
import tempfile
import threading
import numpy as np

_GROUP=64
_VERSION=1
_MANIFEST="raw-feature.json"

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for x in iter(lambda:f.read(1<<20),b""):h.update(x)
    return h.hexdigest()

def _quantize(x,bits,padded):
    if x.shape[1]!=padded:
        x=np.pad(x,((0,0),(0,padded-x.shape[1])),mode="edge")
    z=x.reshape(len(x),-1,_GROUP)
    lo=z.min(-1).astype(np.float16)
    step=((z.max(-1)-lo.astype(np.float32))/((1<<bits)-1)).astype(np.float16)
    step=np.maximum(step,np.float16(2**-24))
    q=np.rint((z-lo[:,:,None].astype(np.float32))/step[:,:,None].astype(np.float32)).clip(0,(1<<bits)-1).astype(np.uint8)
    return (q if bits==8 else q[...,::2]|(q[...,1::2]<<4)),lo,step

def _decode(codes,lo,step,bits,features):
    if bits==4:
        q=np.empty(codes.shape[:-1]+(_GROUP,),np.uint8)
        q[...,::2]=codes&15;q[...,1::2]=codes>>4
    else:q=codes
    values=q.astype(np.float32)*step.astype(np.float32)[...,None]+lo.astype(np.float32)[...,None]
    return values.reshape(len(q),-1)[:,:features]

def write_raw_features(path,features,*,bits=8,valid=None,coordinates=None,chunk_rows=4096,metadata=None):
    """Write a new immutable HWC store; no existing destination is overwritten.

    Finite float inputs within FP16 range are accepted. Groups of 64 channels
    have their own FP16 offset and step; the last group is padded by repeating
    its final component. Invalid cells are omitted from storage and read as
    zeros, with a separate exact mask; valid zero vectors remain valid.
    coordinates, if present, are a numeric H��W��2 array, stored only for valid cells.
    """
    path=Path(path).resolve()
    if path.exists():raise FileExistsError(path)
    x=np.asarray(features)
    if x.ndim!=3 or any(n<=0 for n in x.shape) or x.dtype.kind!="f":raise ValueError("expected nonempty floating HWC array")
    if isinstance(bits,bool) or bits not in (4,8):raise ValueError("bits must be 4 or 8")
    if isinstance(chunk_rows,bool) or not isinstance(chunk_rows,int) or chunk_rows<1:raise ValueError("chunk_rows must be a positive integer")
    h,w,c=map(int,x.shape);padded=((c+_GROUP-1)//_GROUP)*_GROUP
    if h*w>np.iinfo(np.int32).max:raise ValueError("grid exceeds v1 index capacity")
    mask=None if valid is None else np.asarray(valid)
    if mask is not None and (mask.dtype!=np.bool_ or mask.shape!=(h,w)):raise ValueError("valid must be a boolean H��W mask")
    ids=None if mask is None else np.flatnonzero(mask)
    n=h*w if ids is None else len(ids)
    if not n:raise ValueError("all-invalid grid is not supported")
    coords=None if coordinates is None else np.asarray(coordinates)
    if coords is not None and (coords.shape!=(h,w,2) or coords.dtype.kind not in "iuf"):
        raise ValueError("coordinates must be numeric H��W��2")
    # Validate caller metadata before allocating any store files; no NaN JSON.
    json.dumps(metadata,allow_nan=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=path.name+".writing-",dir=path.parent))
    arrays={};handles=[]
    def allocate(name,shape,dtype):
        a=np.lib.format.open_memmap(stage/(name+".npy"),mode="w+",shape=shape,dtype=dtype)
        handles.append(a);arrays[name]={"shape":list(shape),"dtype":np.dtype(dtype).str};return a
    try:
        cg=padded//_GROUP
        codes=allocate("codes",(n,cg,_GROUP if bits==8 else _GROUP//2),np.uint8)
        low=allocate("offset",(n,cg),np.float16);scale=allocate("scale",(n,cg),np.float16)
        if ids is not None:
            rm=allocate("rowmap",(h,w),np.int32);rm[:]=-1;rm.ravel()[ids]=np.arange(n,dtype=np.int32)
            gi=allocate("grid_index",(n,),np.int32);gi[:]=ids
        cv=None if coords is None else allocate("coordinates",(n,2),coords.dtype)
        for a in range(0,n,chunk_rows):
            b=min(a+chunk_rows,n)
            flat=np.arange(a,b,dtype=np.int64) if ids is None else ids[a:b]
            y=flat//w;z=flat%w;v=x[y,z].astype(np.float32)
            if not np.isfinite(v).all() or np.abs(v).max()>65504:
                raise ValueError("valid features must be finite and within FP16 range")
            q,lo,st=_quantize(v,bits,padded)
            if not np.isfinite(lo).all() or not np.isfinite(st).all():
                raise ValueError("unrepresentable affine parameters")
            codes[a:b]=q;low[a:b]=lo;scale[a:b]=st
            if cv is not None:
                vcoord=coords[y,z]
                if not np.isfinite(vcoord).all():raise ValueError("invalid valid-cell coordinates")
                cv[a:b]=vcoord
        for a in handles:a.flush()
        for a in handles:a._mmap.close()
        handles.clear()
        for name,info in arrays.items():
            p=stage/(name+".npy");info.update(bytes=p.stat().st_size,sha256=_sha(p))
        manifest={"format":"raw-feature","version":_VERSION,"shape":[h,w,c],"padded_channels":padded,
                  "bits":bits,"group":_GROUP,"valid_rows":n,"sparse":ids is not None,
                  "arrays":arrays,"metadata":metadata}
        (stage/_MANIFEST).write_text(json.dumps(manifest,sort_keys=True,allow_nan=False),encoding="utf-8")
        if path.exists():raise FileExistsError(path)
        stage.rename(path)
        return path
    except Exception:
        # Leave an incomplete staging directory, never a half-written final store.
        for a in handles:
            try:a._mmap.close()
            except Exception:pass
        raise

@dataclass(frozen=True)
class RawSearchResult:
    coordinates: np.ndarray
    scores: np.ndarray
    """Scores are computed on reconstructed, not original, features."""

class RawFeatureArray:
    """Read-only float32 logical feature grid and exact valid mask.

    Verification hashes stored bytes and checks index consistency once at open.
    For trusted immutable data, verify=False avoids that I/O but still validates
    manifest and shapes. Returned arrays are copies, not writable store views.
    """
    dtype=np.dtype("float32");ndim=3;representation="lossy raw features"
    def __init__(self,path,*,verify=True):
        self.path=Path(path).resolve();self.verify=bool(verify);self._lock=threading.RLock();self._a={}
        raw=(self.path/_MANIFEST).read_bytes()
        self._identity=hashlib.sha256(raw).hexdigest();m=json.loads(raw)
        if m.get("format")!="raw-feature" or m.get("version")!=_VERSION or m.get("group")!=_GROUP:raise ValueError("unsupported raw-feature format")
        def pos(n):return isinstance(n,int) and not isinstance(n,bool) and n>0
        shape=m.get("shape",[])
        if len(shape)!=3 or not all(pos(k) for k in shape):raise ValueError("invalid shape")
        h,w,c=shape;self.shape=tuple(shape);self.bits=m.get("bits")
        self.sparse=m.get("sparse")
        if self.bits not in (4,8) or type(self.sparse) is not bool or h*w>np.iinfo(np.int32).max:raise ValueError("invalid manifest")
        n=m.get("valid_rows");p=((c+_GROUP-1)//_GROUP)*_GROUP
        if not pos(n) or n>h*w or (not self.sparse and n!=h*w) or m.get("padded_channels")!=p:raise ValueError("invalid row inventory")
        self.valid_rows=n;self.metadata=m.get("metadata");a=m.get("arrays",{})
        expected={"codes":((n,p//_GROUP,_GROUP if self.bits==8 else _GROUP//2),np.dtype("uint8")),
                  "offset":((n,p//_GROUP),np.dtype("float16")),
                  "scale":((n,p//_GROUP),np.dtype("float16"))}
        if self.sparse:expected.update(rowmap=((h,w),np.dtype("int32")),grid_index=((n,),np.dtype("int32")))
        if "coordinates" in a:
            cd=np.dtype(a["coordinates"]["dtype"])
            if cd.kind not in "iuf":raise ValueError("invalid coordinate type")
            expected["coordinates"]=((n,2),cd)
        if set(a)!=set(expected):raise ValueError("unexpected store components")
        try:
            for k,(s,dtype) in expected.items():
                f=self.path/(k+".npy")
                if f.is_symlink() or not f.is_file() or f.stat().st_size!=a[k].get("bytes"):raise ValueError("missing or truncated component: "+k)
                if verify and _sha(f)!=a[k].get("sha256"):raise ValueError("digest mismatch: "+k)
                z=np.load(f,mmap_mode="r",allow_pickle=False)
                self._a[k]=z
                if z.shape!=s or z.dtype!=dtype or list(s)!=a[k]["shape"] or dtype.str!=a[k]["dtype"]:raise ValueError("component shape or dtype mismatch: "+k)
            if verify:
                if not np.isfinite(self._a["offset"]).all() or not np.isfinite(self._a["scale"]).all() or np.any(self._a["scale"]<=0):raise ValueError("invalid quantizer parameters")
                if self.sparse:
                    flat=self._a["rowmap"].ravel();idx=np.flatnonzero(flat>=0)
                    if np.any(flat<-1) or len(idx)!=n or not np.array_equal(idx,self._a["grid_index"]) or not np.array_equal(flat[idx],np.arange(n)):raise ValueError("invalid sparse mapping")
                if "coordinates" in self._a and not np.isfinite(self._a["coordinates"]).all():raise ValueError("invalid coordinates")
        except Exception:
            self.close();raise
        self.storage_bytes=len(raw)+sum(a[k]["bytes"] for k in a)
    @property
    def chunks(self):return (min(16,self.shape[0]),min(16,self.shape[1]),self.shape[2])
    def __enter__(self):self._check();return self
    def __exit__(self,*exc):self.close()
    def close(self):
        if hasattr(self,"_lock"):
            with self._lock:
                for a in self._a.values():
                    mm=getattr(a,"_mmap",None)
                    if mm is not None:mm.close()
                self._a.clear()
    def __del__(self):self.close()
    def _check(self):
        if not self._a:raise ValueError("array is closed")
    def __getstate__(self):
        with self._lock:self._check();return str(self.path),self.verify,self._identity
    def __setstate__(self,state):
        path,verify,identity=state;self.__init__(path,verify=verify)
        if identity!=self._identity:self.close();raise ValueError("store changed since graph construction")
    def __dask_tokenize__(self):return ("visual-debias-raw-feature-v1",str(self.path),self.verify,self._identity)
    def _ids(self,y0,x0,y1,x1):
        h,w,c=self.shape
        if not (0<=y0<=y1<=h and 0<=x0<=x1<=w):raise IndexError("bad ROI")
        if self.sparse:return np.asarray(self._a["rowmap"][y0:y1,x0:x1]).copy()
        return np.arange(y0,y1,dtype=np.int64)[:,None]*w+np.arange(x0,x1,dtype=np.int64)[None,:]
    def _decode_rows(self,ids):
        if not len(ids):return np.empty((0,self.shape[2]),np.float32)
        return _decode(self._a["codes"][ids],self._a["offset"][ids],self._a["scale"][ids],self.bits,self.shape[2])
    def iter_rows(self, *, chunk_rows=4096):
        """Yield at most chunk_rows valid decoded rows in grid row-major order.

        Sparse invalid cells are omitted; valid zero rows are retained.
        The arrays in each batch own their memory, so the store can be closed
        after consuming the iterator. Values are never normalized here.
        """
        from .feature_rows import FeatureRowBatch, _chunk_limit
        chunk_rows = _chunk_limit(chunk_rows)
        with self._lock:
            self._check()
        for start in range(0, self.valid_rows, chunk_rows):
            with self._lock:
                self._check()
                ids = np.arange(start, min(start + chunk_rows, self.valid_rows), dtype=np.int64)
                flat = self._a["grid_index"][ids].astype(np.int64) if self.sparse else ids
                batch = FeatureRowBatch(np.stack((flat // self.shape[1], flat % self.shape[1]), axis=1),
                                        self._decode_rows(ids))
            yield batch

    def iter_torch_rows(self, *, device="cpu", chunk_rows=4096):
        """Yield bounded reconstructed raw row batches on a PyTorch device.

        Codes and FP16 quantizer parameters are transferred before decoding.
        Grid coordinates remain owned NumPy arrays; values are float32 tensors.
        No normalization or precision change relative to the stored codec is
        implied. PyTorch is optional and imported only when this method is used.
        """
        from .feature_rows import TorchFeatureRowBatch, _chunk_limit
        import torch
        chunk_rows = _chunk_limit(chunk_rows)
        device = torch.device(device)
        if device.type == "meta":
            raise ValueError("device must store real feature values")
        with self._lock:
            self._check()
        def transfer(a):
            return torch.from_numpy(np.array(a, copy=True, order="C")).to(device)
        for start in range(0, self.valid_rows, chunk_rows):
            stop = min(start + chunk_rows, self.valid_rows)
            with self._lock:
                self._check()
                flat = (self._a["grid_index"][start:stop].astype(np.int64)
                        if self.sparse else np.arange(start, stop, dtype=np.int64))
                coordinates = np.stack((flat // self.shape[1], flat % self.shape[1]), axis=1)
                codes = transfer(self._a["codes"][start:stop])
                lo = transfer(self._a["offset"][start:stop])
                step = transfer(self._a["scale"][start:stop])
            if self.bits == 4:
                codes = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(
                    stop - start, -1, _GROUP)
            values = (codes.float() * step.float()[..., None] + lo.float()[..., None])
            values = values.reshape(stop - start, -1)[:, :self.shape[2]]
            yield TorchFeatureRowBatch(coordinates, values)


    def decode_roi(self,y0,x0,y1,x1):
        with self._lock:
            self._check();ids=self._ids(y0,x0,y1,x1).ravel();out=np.zeros((len(ids),self.shape[2]),np.float32);ok=ids>=0
            out[ok]=self._decode_rows(ids[ok]);return out.reshape(y1-y0,x1-x0,self.shape[2])
    def valid_roi(self,y0,x0,y1,x1):
        with self._lock:self._check();return self._ids(y0,x0,y1,x1)>=0
    def coordinates_roi(self,y0,x0,y1,x1):
        """Return (coordinate array, validity mask); invalid coordinates are zero."""
        with self._lock:
            self._check()
            if "coordinates" not in self._a:raise ValueError("store has no physical coordinates")
            ids=self._ids(y0,x0,y1,x1);ok=ids>=0;out=np.zeros(ids.shape+(2,),self._a["coordinates"].dtype);out[ok]=self._a["coordinates"][ids[ok]]
            return out,ok
    def search(self,query,*,k=10,metric="cosine",chunk_rows=4096):
        """Exact top-k of reconstructed valid rows, bounded-memory scan.
        No speed/accuracy guarantee relative to original-feature retrieval.
        """
        q=np.asarray(query,dtype=np.float32)
        if q.shape!=(self.shape[2],) or not np.isfinite(q).all():raise ValueError("bad query")
        if metric not in ("cosine","l2") or not isinstance(k,int) or isinstance(k,bool) or k<1 or not isinstance(chunk_rows,int) or chunk_rows<1:raise ValueError("bad search options")
        qnorm=float(np.linalg.norm(q.astype(np.float64)))
        if metric=="cosine" and not qnorm:raise ValueError("cosine query is zero")
        q64=q.astype(np.float64)
        with self._lock:
            self._check();idx=np.empty(0,np.int64);score=np.empty(0,np.float64)
            for a in range(0,self.valid_rows,chunk_rows):
                rows=np.arange(a,min(a+chunk_rows,self.valid_rows));v=self._decode_rows(rows).astype(np.float64)
                if metric=="cosine":s=(v@q64)/(np.maximum(np.linalg.norm(v,axis=1),1e-30)*qnorm)
                else:s=-np.sum((v-q64)**2,axis=1)
                idx=np.concatenate((idx,rows));score=np.concatenate((score,s))
                order=np.lexsort((idx,-score))[:k];idx=idx[order];score=score[order]
            flat=self._a["grid_index"][idx].astype(np.int64) if self.sparse else idx
            return RawSearchResult(np.stack((flat//self.shape[1],flat%self.shape[1]),axis=1),score)
    def __getitem__(self,key):
        if not isinstance(key,tuple):key=(key,)
        if sum(k is Ellipsis for k in key)>1:raise IndexError("multiple ellipses")
        if any(k is Ellipsis for k in key):
            i=next(i for i,k in enumerate(key) if k is Ellipsis);key=key[:i]+(slice(None),)*(4-len(key))+key[i+1:]
        key+= (slice(None),)*(3-len(key))
        if len(key)!=3:raise IndexError("expected up to 3 indices")
        dims=[]
        for k,n in zip(key,self.shape):
            if isinstance(k,slice):dims.append((range(*k.indices(n)),False));continue
            if isinstance(k,(bool,np.bool_)):raise IndexError("boolean indexing unsupported")
            try:v=operator.index(k)
            except TypeError as e:raise IndexError("only basic indexing supported") from e
            if v<0:v+=n
            if not 0<=v<n:raise IndexError("index out of range")
            dims.append((range(v,v+1),True))
        with self._lock:
            self._check()
            if any(not len(r) for r,_ in dims):return np.empty(tuple(len(r) for r,i in dims if not i),np.float32)
            y,x,c=[r for r,_ in dims];y0=min(y[0],y[-1]);x0=min(x[0],x[-1])
            arr=self.decode_roi(y0,x0,max(y[0],y[-1])+1,max(x[0],x[-1])+1)
            for axis,(r,off) in enumerate(((y,y0),(x,x0),(c,0))):
                if r.step==1:
                    sl=[slice(None)]*3;sl[axis]=slice(r[0]-off,r[-1]-off+1);arr=arr[tuple(sl)]
                else:arr=np.take(arr,np.arange(r.start,r.stop,r.step)-off,axis=axis)
            axes=tuple(i for i,(_,integer) in enumerate(dims) if integer)
            return np.squeeze(arr,axis=axes) if axes else arr
    def as_dask(self,*,chunks=None):
        import dask.array as da
        return da.from_array(self,chunks=self.chunks if chunks is None else chunks,fancy=False,asarray=True,meta=np.empty((0,0,0),np.float32))

def open_feature_array(path,*,scene=None,verify=True):
    """Open either raw-feature or normalized SpatialPQ immutable array format.
    No conversion between raw and unit-normalized representations is implied.
    """
    path=Path(path)
    if (path/_MANIFEST).is_file():
        if scene is not None:raise ValueError("raw feature store has no collection scene selector")
        return RawFeatureArray(path,verify=verify)
    from .spatial_array import SpatialPQArray
    return SpatialPQArray(path,scene=scene,verify=verify)

