"""Spatially anchored product-quantized feature index (format 1).
Search is exact for compressed-domain scores, not for the original features.
Numerical-only serialization; no pickle or model-runtime dependency.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import hashlib,json,math,time
import numpy as np
VERSION=1
PAGE=4096
FILES=("basis.npy","books.npy","anchors.npy","prefix.npy","suffix.npy","bounds.npy")
def _sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def _normalize(x):
    a=np.asarray(x,dtype=np.float32)
    if not np.isfinite(a).all():raise ValueError("features contain non-finite values")
    n=np.linalg.norm(a,axis=-1,keepdims=True)
    if np.any(n<=1e-12) or not np.isfinite(n).all():raise ValueError("feature must have nonzero norm")
    return a/n
def _shape(a):
    if a.ndim!=3 or any(n<=0 for n in a.shape):raise ValueError("expected nonempty H x W x C")
    return tuple(map(int,a.shape))
def _blocks(h,w,b):
    for y in range(0,h,b):
        for x in range(0,w,b):yield y,x,min(h,y+b),min(w,x+b)
def _order(h,w,b):
    order=[];block=[]
    for j,(y,x,ye,xe) in enumerate(_blocks(h,w,b)):
        a=(np.arange(y,ye,dtype=np.int64)[:,None]*w+np.arange(x,xe,dtype=np.int64)[None,:]).ravel()
        order.append(a);block.append(np.full(len(a),j,np.int64))
    o=np.concatenate(order);ids=np.concatenate(block);inv=np.empty(h*w,np.int64);inv[o]=np.arange(h*w)
    return o,inv,ids
def _top(scores,rows,k,order):
    """Score descending, raster-id ascending exact tie policy."""
    scores=np.asarray(scores,dtype=np.float64);rows=np.asarray(rows,dtype=np.int64)
    if len(scores)!=len(rows) or not 1<=k<=len(rows):raise ValueError("invalid top-k")
    if len(scores)>k:
        threshold=np.partition(scores,len(scores)-k)[len(scores)-k]
        m=scores>=threshold;scores=scores[m];rows=rows[m]
    z=np.lexsort((order[rows],-scores))[:k]
    return rows[z],scores[z]
def _lut_sum(codes,table,chunk=8192):
    codes=np.asarray(codes)
    if codes.ndim!=2 or codes.shape[1]!=table.shape[0]:raise ValueError("incompatible table")
    if codes.size and codes.max()>=table.shape[1]:raise ValueError("invalid codeword")
    ids=np.arange(codes.shape[1])[None,:]
    return np.concatenate([np.sum(table[ids,codes[i:i+chunk]],axis=1,dtype=np.float64)
                           for i in range(0,len(codes),chunk)]) if len(codes) else np.empty(0,np.float64)
def _closest(x,books,chunk=8192):
    out=np.empty((len(x),len(books)),np.uint8)
    for j,b in enumerate(books):
        v=x[:,j*2:(j+1)*2]
        for st in range(0,len(v),chunk):
            p=v[st:st+chunk];ds=np.sum(p*p,1)[:,None]+np.sum(b*b,1)[None,:]-2*p@b.T
            out[st:st+len(p),j]=np.argmin(ds,axis=1).astype(np.uint8)
    return out
def _kmeans(x,k,iters,rng):
    c=x[rng.choice(len(x),k,replace=False)].copy()
    for _ in range(iters):
        ds=np.sum(x*x,1)[:,None]+np.sum(c*c,1)[None,:]-2*x@c.T
        ids=ds.argmin(1);counts=np.bincount(ids,minlength=k)
        sums=np.zeros_like(c);np.add.at(sums,ids,x);good=counts>0
        c[good]=sums[good]/counts[good,None]
    return c

@dataclass(frozen=True)
class SearchResult:
    coordinates:np.ndarray
    scores:np.ndarray
    candidate_count:int
    read_bytes:int
    range_requests:int
    mode:str
    elapsed_seconds:float

@dataclass(frozen=True)
class SpatialPQCodec:
    """Train-only residual basis and 2-D product quantizers."""
    basis:np.ndarray
    books:np.ndarray
    block_size:int=16
    def __post_init__(self):
        basis=np.array(self.basis,dtype=np.float32,copy=True);books=np.array(self.books,dtype=np.float32,copy=True)
        if basis.ndim!=2 or books.ndim!=3 or books.shape[2]!=2:raise ValueError("basis C x 2M; books M x K x 2")
        if not (2<=len(books) and 2<=books.shape[1]<=256 and basis.shape[1]==2*len(books)<=basis.shape[0]):raise ValueError("invalid basis/codebook dimensions")
        if not np.isfinite(basis).all() or not np.isfinite(books).all():raise ValueError("non-finite calibration")
        if not np.allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-3,rtol=0):raise ValueError("basis must be orthonormal")
        if not isinstance(self.block_size,(int,np.integer)) or not 1<=self.block_size<=256:raise ValueError("invalid block size")
        basis.setflags(write=False);books.setflags(write=False)
        object.__setattr__(self,"basis",basis);object.__setattr__(self,"books",books)
        object.__setattr__(self,"block_size",int(self.block_size))
    @property
    def channels(self):return self.basis.shape[0]
    @property
    def groups(self):return len(self.books)
    @classmethod
    def fit(cls,maps:Iterable[np.ndarray],*,rank:int,block_size:int=16,centroids:int=256,samples_per_map:int=6000,iterations:int=16,seed:int=0,device:str="cpu"):
        """Fit on independent feature maps, without task labels.
        Maps may be mmap-backed arrays. Select samples before processing.
        CUDA is optional and is used only if explicitly requested.
        """
        if not isinstance(rank,(int,np.integer)) or rank<4 or rank%2:raise ValueError("rank must be even and >=4")
        if not (2<=centroids<=256 and samples_per_map>=1 and iterations>=1 and 1<=block_size<=256):raise ValueError("invalid fit parameters")
        rng=np.random.default_rng(seed);parts=[];channels=None
        for f in maps:
            h,w,c=_shape(f)
            if channels is None:channels=c
            if c!=channels or rank>c:raise ValueError("inconsistent rank/channels")
            chosen=np.zeros(h*w,bool);chosen[rng.choice(h*w,min(h*w,samples_per_map),replace=False)]=True;chosen=chosen.reshape(h,w)
            for y,x,ye,xe in _blocks(h,w,block_size):
                use=chosen[y:ye,x:xe].ravel()
                if not use.any():continue
                z=_normalize(f[y:ye,x:xe].reshape(-1,c));a=z.mean(0).astype(np.float16).astype(np.float32)
                parts.append((z-a)[use])
        if not parts:raise ValueError("no samples")
        X=np.concatenate(parts)
        if len(X)<centroids:raise ValueError("fewer samples than centroids")
        if device=="cpu":
            _,V=np.linalg.eigh((X.T@X/len(X)).astype(np.float64));basis=V[:,::-1][:,:rank].astype(np.float32);z=X@basis
            books=np.stack([_kmeans(z[:,j:j+2],centroids,iterations,rng) for j in range(0,rank,2)])
        else:
            try:import torch
            except ImportError as e:raise RuntimeError("install optional GPU dependencies") from e
            if not device.startswith("cuda") or not torch.cuda.is_available():raise ValueError("CUDA unavailable")
            x=torch.as_tensor(X,device=device);_,V=torch.linalg.eigh(x.T@x/len(X));basis=V.flip(1)[:,:rank].contiguous();z=x@basis;out=[]
            for j in range(0,rank,2):
                t=z[:,j:j+2];b=t[rng.choice(len(t),centroids,replace=False)].clone()
                for _ in range(iterations):
                    ids=torch.cdist(t,b).argmin(1);count=torch.bincount(ids,minlength=centroids)
                    sums=torch.zeros_like(b).index_add_(0,ids,t);b=torch.where(count[:,None]>0,sums/count.clamp_min(1)[:,None],b)
                out.append(b.cpu().numpy())
            basis=basis.cpu().numpy();books=np.stack(out)
        return cls(basis,books,block_size)
    def save(self,path):
        with Path(path).open("xb") as f:np.savez(f,basis=self.basis,books=self.books,block_size=np.asarray(self.block_size,np.int64))
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!={"basis","books","block_size"}:raise ValueError("invalid calibration file")
            return cls(z["basis"],z["books"],int(z["block_size"]))
    def encode(self,features,path,*,device="cpu",batch_rows=8192):
        """Create new index; manifest written last. No overwrite on failure."""
        h,w,c=_shape(features)
        if c!=self.channels or batch_rows<1:raise ValueError("feature dimension or batch invalid")
        n=h*w;m=self.groups;split=m//2;b=self.block_size;nb=math.ceil(h/b)*math.ceil(w/b)
        dest=Path(path);dest.mkdir(parents=True,exist_ok=False)
        np.save(dest/"basis.npy",self.basis,allow_pickle=False);np.save(dest/"books.npy",self.books,allow_pickle=False)
        anchors=np.lib.format.open_memmap(dest/"anchors.npy",mode="w+",dtype=np.float16,shape=(nb,c))
        pref=np.lib.format.open_memmap(dest/"prefix.npy",mode="w+",dtype=np.uint8,shape=(n,split))
        suff=np.lib.format.open_memmap(dest/"suffix.npy",mode="w+",dtype=np.uint8,shape=(n,m-split))
        bounds=np.lib.format.open_memmap(dest/"bounds.npy",mode="w+",dtype=np.float32,shape=(n,2))
        if device!="cpu":
            try:import torch
            except ImportError as e:raise RuntimeError("install optional GPU dependencies") from e
            if not device.startswith("cuda") or not torch.cuda.is_available():raise ValueError("CUDA unavailable")
            bt=torch.as_tensor(np.array(self.basis),device=device);bk=torch.as_tensor(np.array(self.books),device=device)
        cursor=0;pending=[];pending_a=[];pending_n=0
        def flush():
            nonlocal cursor,pending,pending_a,pending_n
            if not pending:return
            res=np.concatenate(pending);aa=np.concatenate(pending_a)
            if device=="cpu":codes=_closest(res@self.basis,self.books)
            else:
                q=torch.as_tensor(res,device=device)@bt
                codes=torch.stack([torch.cdist(q[:,j*2:(j+1)*2],bk[j]).argmin(1).to(torch.uint8) for j in range(m)],dim=1).cpu().numpy()
            coeff=self.books[np.arange(m)[None,:],codes].reshape(len(codes),-1).astype(np.float64)
            reconstruction=aa.astype(np.float64)+coeff@self.basis.astype(np.float64).T
            dn=np.linalg.norm(reconstruction,axis=1)
            if np.any(dn<=1e-8) or not np.isfinite(dn).all():raise ValueError("degenerate reconstruction")
            sn=np.linalg.norm(coeff[:,split*2:],axis=1)
            den32=dn.astype(np.float32);sn32=np.nextafter(sn.astype(np.float32),np.float32(np.inf))
            if not np.isfinite(den32).all() or not np.isfinite(sn32).all():raise ValueError("norm overflow")
            e=cursor+len(codes);pref[cursor:e]=codes[:,:split];suff[cursor:e]=codes[:,split:];bounds[cursor:e]=np.stack([den32,sn32],-1)
            cursor=e;pending=[];pending_a=[];pending_n=0
        for j,(y,x,ye,xe) in enumerate(_blocks(h,w,b)):
            z=_normalize(features[y:ye,x:xe].reshape(-1,c));a=z.mean(0).astype(np.float16);anchors[j]=a
            af=a.astype(np.float32);pending.append(z-af);pending_a.append(np.broadcast_to(af,z.shape).copy());pending_n+=len(z)
            if pending_n>=batch_rows:flush()
        flush()
        if cursor!=n:raise RuntimeError("coverage mismatch")
        for f in (anchors,pref,suff,bounds):f.flush()
        del anchors,pref,suff,bounds
        manifest={"format":"visual-debias-spatial-pq","version":VERSION,"shape":[h,w,c],"block_size":b,"split":split,"groups":m,
                  "centroids":int(self.books.shape[1]),"score":"dot(query, anchor + basis @ residual) / stored_fp32_reconstruction_norm",
                  "files":{f:{"bytes":(dest/f).stat().st_size,"sha256":_sha(dest/f)} for f in FILES}}
        with (dest/"index.json").open("x",encoding="utf-8") as f:json.dump(manifest,f,sort_keys=True,indent=2)
        return SpatialPQIndex.open(dest)

class _PageReader:
    """Per-query page-range reader; actual file API byte counts."""
    def __init__(self,path):
        self.mm=np.load(path,mmap_mode="r",allow_pickle=False);self.offset=int(self.mm.offset);self.n,self.width=self.mm.shape
        self.path=Path(path);self.size=self.path.stat().st_size;self.cache={};self.bytes=0;self.requests=0;self.f=self.path.open("rb",buffering=0)
    def __enter__(self):return self
    def __exit__(self,*args):
        self.f.close()
        self.mm._mmap.close()
    def rows(self,rows):
        rows=np.asarray(rows,dtype=np.int64)
        if rows.ndim!=1 or np.any(rows<0) or np.any(rows>=self.n):raise ValueError("row out of range")
        if not len(rows):return np.empty((0,self.width),np.uint8)
        start=rows*self.width+self.offset;a=start//PAGE;b=(start+self.width-1)//PAGE
        if self.width>PAGE:raise ValueError("suffix record too wide")
        pages=np.unique(np.r_[a,b]);missing=[int(p) for p in pages if int(p) not in self.cache];runs=[]
        for p in missing:
            if runs and runs[-1][-1]+1==p:runs[-1].append(p)
            else:runs.append([p])
        for run in runs:
            pos=run[0]*PAGE;want=min(len(run)*PAGE,self.size-pos);self.f.seek(pos);data=self.f.read(want)
            if len(data)!=want:raise IOError("short range read")
            self.bytes+=len(data);self.requests+=1
            for j,p in enumerate(run):self.cache[p]=data[j*PAGE:(j+1)*PAGE].ljust(PAGE,b"\0")
        buf=np.frombuffer(b"".join(self.cache[int(p)] for p in pages),np.uint8)
        # Adjacent pages of a crossing record are adjacent in the
        # sorted page buffer. Map each record once, rather than every byte.
        slots=np.searchsorted(pages,start//PAGE)
        starts=slots*PAGE+start%PAGE
        return buf[starts[:,None]+np.arange(self.width)[None,:]].copy()

class SpatialPQIndex:
    """Read-only index. Default open hashes every component once.
    For verify=False callers must trust an already verified immutable index;
    checksum validation is not cryptographic authentication.
    """
    def __init__(self,path,manifest,codec,prefix,suffix,anchors,bounds,verified,roi_only=False):
        self.path=Path(path);self.manifest=manifest;self.codec=codec
        self.shape=tuple(manifest["shape"]);self.split=manifest["split"]
        self.prefix=prefix;self.suffix=suffix;self.anchors=anchors;self.bounds=bounds
        self.roi_only=bool(roi_only)
        if self.roi_only:self.order=self.inverse=self.block_ids=None
        else:self.order,self.inverse,self.block_ids=_order(*self.shape[:2],codec.block_size)
        self.verified=verified;self._closed=False
    def close(self):
        if not self._closed:
            for a in (self.prefix,self.suffix,self.anchors,self.bounds):a._mmap.close()
            self._closed=True
    def __enter__(self):
        if self._closed:raise ValueError('index is closed')
        return self
    def __exit__(self,*args):self.close()
    @classmethod
    def open(cls,path,*,verify=True,dictionary_dir=None,roi_only=False):
        p=Path(path);m=json.loads((p/"index.json").read_text(encoding="utf-8"))
        if m.get("format")!="visual-debias-spatial-pq" or m.get("version")!=VERSION:raise ValueError("unsupported/incomplete index")
        shape=m.get("shape")
        if not isinstance(shape,list) or len(shape)!=3 or any(type(n)!=int or n<=0 for n in shape):raise ValueError("invalid shape")
        h,w,c=shape;n=h*w
        if set(m.get("files",{}))!=set(FILES):raise ValueError("invalid index file manifest")
        shared=m.get("shared_dictionary",False)
        if type(shared)!=bool or shared!=(dictionary_dir is not None):raise ValueError("shared dictionary must be explicitly supplied for collection index")
        dictionary=Path(dictionary_dir) if shared else p
        for name in FILES:
            f=(dictionary if name in ("basis.npy","books.npy") else p)/name;rec=m["files"][name]
            if not f.is_file() or f.stat().st_size!=rec.get("bytes"):raise ValueError("missing/truncated component "+name)
            if verify and _sha(f)!=rec.get("sha256"):raise ValueError("checksum mismatch "+name)
        codec=SpatialPQCodec(np.load(dictionary/"basis.npy",allow_pickle=False),np.load(dictionary/"books.npy",allow_pickle=False),m["block_size"]);split=m["split"]
        if type(split)!=int or not 1<=split<codec.groups or c!=codec.channels or m.get("groups")!=codec.groups or m.get("centroids")!=codec.books.shape[1]:raise ValueError("invalid calibration metadata")
        def arr(name,shape,dtype):
            a=np.load(p/name,mmap_mode="r",allow_pickle=False)
            if a.shape!=shape or a.dtype!=np.dtype(dtype):raise ValueError("invalid array "+name)
            return a
        prefix=arr("prefix.npy",(n,split),"uint8");suffix=arr("suffix.npy",(n,codec.groups-split),"uint8")
        anchors=arr("anchors.npy",(math.ceil(h/codec.block_size)*math.ceil(w/codec.block_size),c),"float16")
        bounds=arr("bounds.npy",(n,2),"float32")
        if not np.isfinite(anchors).all() or not np.isfinite(bounds).all() or np.any(bounds[:,0]<=0) or np.any(bounds[:,1]<0):raise ValueError("invalid anchor/bound")
        return cls(p,m,codec,prefix,suffix,anchors,bounds,verify,roi_only)
    @property
    def storage_bytes(self):
        return (self.path/"index.json").stat().st_size+sum((self.path/f).stat().st_size for f in FILES if not (self.manifest.get("shared_dictionary",False) and f in ("basis.npy","books.npy")))
    def decode_roi(self,y0,x0,y1,x1):
        """Decode native token ROI [y0:y1,x0:x1], no whole map decode."""
        if self._closed:raise ValueError('index is closed')
        h,w,c=self.shape
        if not all(isinstance(v,(int,np.integer)) for v in (y0,x0,y1,x1)) or not (0<=y0<y1<=h and 0<=x0<x1<=w):raise ValueError("invalid ROI")
        # Compute block-major layout directly, including ragged bottom/right
        # blocks; ROI-only readers do not allocate full-scene index arrays.
        b=self.codec.block_size
        yy=np.arange(y0,y1,dtype=np.int64)[:,None];xx=np.arange(x0,x1,dtype=np.int64)[None,:]
        by=yy//b;bx=xx//b
        bh=np.minimum(b,h-by*b);bw=np.minimum(b,w-bx*b)
        rows=(by*b*w+bx*b*bh+(yy%b)*bw+xx%b).ravel()
        block_ids=np.broadcast_to(by*math.ceil(w/b)+bx,(y1-y0,x1-x0)).ravel()
        codes=np.concatenate([self.prefix[rows],self.suffix[rows]],axis=1)
        if codes.max()>=self.codec.books.shape[1]:raise ValueError("invalid codeword")
        co=self.codec.books[np.arange(self.codec.groups)[None,:],codes].reshape(len(rows),-1).astype(np.float64)
        z=self.anchors[block_ids].astype(np.float64)+co@self.codec.basis.astype(np.float64).T
        return (z/self.bounds[rows,0,None]).astype(np.float32).reshape(y1-y0,x1-x0,c)
    def search(self,query,k=10,*,mode="certified",candidate_budget=512):
        """Certified exact compressed-domain ranking, full reference or fixed-budget approximate."""
        if self._closed:raise ValueError('index is closed')
        if self.roi_only:raise ValueError('ROI-only reader; open a search-enabled index')
        start=time.perf_counter();q=np.asarray(query,dtype=np.float64)
        if q.shape!=(self.shape[2],) or not np.isfinite(q).all() or not np.isfinite(np.linalg.norm(q)) or np.linalg.norm(q)<=1e-12:raise ValueError("invalid query")
        q=q/np.linalg.norm(q);n=len(self.prefix)
        if type(k)!=int or not 1<=k<=n:raise ValueError("invalid k")
        if mode not in ("certified","full","approximate"):raise ValueError("invalid search mode")
        if mode=="approximate" and (type(candidate_budget)!=int or candidate_budget<k):raise ValueError("candidate_budget must be >= k")
        basis=self.codec.basis.astype(np.float64);books=self.codec.books.astype(np.float64);u=q@basis
        lut=np.sum(books*u.reshape(self.codec.groups,1,2),axis=-1,dtype=np.float64)
        den=np.asarray(self.bounds[:,0],dtype=np.float64);sn=np.asarray(self.bounds[:,1],dtype=np.float64)
        anchor_score=self.anchors.astype(np.float64)@q
        ps=(anchor_score[self.block_ids]+_lut_sum(self.prefix,lut[:self.split]))/den
        with _PageReader(self.path/"suffix.npy") as rd:
            if mode=="full":
                rd.f.seek(rd.offset);data=rd.f.read(rd.n*rd.width)
                if len(data)!=rd.n*rd.width:raise IOError("short full read")
                rd.bytes=len(data);rd.requests=1;rows=np.arange(n,dtype=np.int64);codes=np.frombuffer(data,np.uint8).reshape(n,rd.width)
            else:
                if mode=="approximate":rows,_=_top(ps,np.arange(n),min(n,candidate_budget),self.order)
                else:
                    seed,_=_top(ps,np.arange(n),min(n,max(k,100)),self.order)
                    exact=ps[seed]+_lut_sum(rd.rows(seed),lut[self.split:])/den[seed]
                    _,s=_top(exact,seed,k,self.order);tau=s[-1]
                    # Cauchy-Schwarz over actual suffix coefficients; norm
                    # stored rounded up. Float64 guard, exact tie policy.
                    radius=np.linalg.norm(u[self.split*2:])*sn/den
                    amplitude=np.linalg.norm(books,axis=-1).max(axis=1).sum()+np.linalg.norm(self.anchors.astype(np.float64),axis=1).max()+1.0
                    guard=1e-10*(1+np.abs(ps)+radius+amplitude/den)
                    upper=np.nextafter(ps+radius+guard+guard[seed].max(),np.inf)
                    rows=np.flatnonzero(upper>=tau)
                    if len(rows)<k:raise RuntimeError("invalid certificate or index")
                codes=rd.rows(rows)
            scores=ps[rows]+_lut_sum(codes,lut[self.split:])/den[rows]
            chosen,scores=_top(scores,rows,k,self.order);ids=self.order[chosen]
            return SearchResult(np.stack([ids//self.shape[1],ids%self.shape[1]],axis=1),scores,len(rows),rd.bytes,rd.requests,mode,time.perf_counter()-start)



