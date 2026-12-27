"""Optional CUDA packed-score search for SpatialPQIndex.

Default uses float64 deterministic score convention. float32 trades precision
for throughput; certificates refer to that backend's compressed-score ranking.
The suffix remains file-backed unless explicitly cached.
"""
from __future__ import annotations
import time
from contextlib import nullcontext
import numpy as np
from .spatial_pq import SpatialPQIndex,SearchResult,_PageReader
class TorchSpatialPQSearcher:
    def __init__(self,index:SpatialPQIndex,*,device="cuda",precision="float64",chunk=8192):
        import torch
        if not device.startswith("cuda") or not torch.cuda.is_available():raise ValueError("CUDA unavailable")
        if precision not in ("float32","float64") or chunk<1:raise ValueError("invalid precision/chunk")
        if index._closed:raise ValueError("index is closed")
        if index.roi_only:raise ValueError("ROI-only reader; open a search-enabled index")
        self.torch=torch;self.index=index;self.device=device;self.precision=precision;self.chunk=int(chunk)
        self.dtype=torch.float64 if precision=="float64" else torch.float32
        self.basis=torch.as_tensor(np.array(index.codec.basis),device=device,dtype=self.dtype)
        self.books=torch.as_tensor(np.array(index.codec.books),device=device,dtype=self.dtype)
        prefix=np.array(index.prefix);assert prefix.max()<index.codec.books.shape[1]
        self.prefix=torch.as_tensor(prefix,device=device)
        self.anchors=torch.as_tensor(np.array(index.anchors),device=device,dtype=self.dtype)
        self.bounds=torch.as_tensor(np.array(index.bounds),device=device,dtype=self.dtype)
        self.order=torch.as_tensor(index.order,device=device);self.block_ids=torch.as_tensor(index.block_ids,device=device)
        self.den=self.bounds[:,0];self.sn=self.bounds[:,1];self._suffix_cache=None
        self._allrows=torch.arange(len(self.prefix),device=device)
        self._amplitude=torch.linalg.vector_norm(self.books,dim=-1).amax(1).sum()+torch.linalg.vector_norm(self.anchors,dim=-1).max()+1.
        self._reader=_PageReader(index.path/"suffix.npy")
        self._closed=False
    def _check(self):
        if self._closed or self.index._closed:raise ValueError("searcher/index is closed")
    @property
    def resident_bytes(self):
        self._check()
        arr=[self.basis,self.books,self.prefix,self.anchors,self.bounds,self.order,self.block_ids,self._allrows,self._amplitude]
        if self._suffix_cache is not None:arr.append(self._suffix_cache)
        return sum(x.numel()*x.element_size() for x in arr)
    def cache_suffix(self):
        self._check()
        a=np.array(self.index.suffix)
        if a.max()>=self.books.shape[1]:raise ValueError("invalid codeword")
        self._suffix_cache=self.torch.as_tensor(a,device=self.device)
    def clear_suffix_cache(self):self._suffix_cache=None
    def close(self):
        if not self._closed:
            self._suffix_cache=None;self._reader.__exit__()
            for name in ("basis","books","prefix","anchors","bounds","order","block_ids","den","sn","_allrows","_amplitude"):setattr(self,name,None)
            self._closed=True
    def __enter__(self):self._check();return self
    def __exit__(self,*args):self.close()
    def _sum(self,codes,lut):
        t=self.torch
        if codes.shape[1]!=len(lut):raise ValueError("invalid codes")
        j=t.arange(codes.shape[1],device=self.device)[None,:]
        return t.cat([lut[j,codes[i:i+self.chunk].long()].sum(-1) for i in range(0,len(codes),self.chunk)]) if len(codes) else t.empty(0,device=self.device,dtype=self.dtype)
    def _top(self,scores,rows,k):
        t=self.torch
        if len(rows)>k:
            values,ii=scores.topk(k+1)
            # Avoid scanning/ranking every row twice unless a tie actually
            # crosses the cutoff; ties are still resolved by raster id.
            if bool(values[k-1]==values[k]):
                z=scores>=values[k-1];scores=scores[z];rows=rows[z]
            else:
                scores=values[:k];rows=rows[ii[:k]]
        # Stable secondary raster id, then stable descending score.
        o=t.argsort(self.order[rows],stable=True);r=t.argsort(scores[o],descending=True,stable=True)[:k];i=o[r]
        return rows[i],scores[i]
    def search(self,query,k=10,*,mode="certified",candidate_budget=512):
        self._check();t=self.torch;idx=self.index;n=len(self.prefix)
        q=np.asarray(query,dtype=np.float64);norm=np.linalg.norm(q)
        if q.shape!=(idx.shape[2],) or not np.isfinite(q).all() or not np.isfinite(norm) or norm<=1e-12:raise ValueError("invalid query")
        if type(k)!=int or not 1<=k<=n:raise ValueError("invalid k")
        if mode not in ("certified","full","cached","approximate"):raise ValueError("invalid mode")
        if mode=="cached" and self._suffix_cache is None:raise ValueError("call cache_suffix first")
        if mode=="approximate" and (type(candidate_budget)!=int or candidate_budget<k):raise ValueError("invalid candidate budget")
        t.cuda.synchronize(self.device);start=time.perf_counter()
        q=t.as_tensor(q/norm,device=self.device,dtype=self.dtype);u=q@self.basis
        lut=(self.books*u.reshape(idx.codec.groups,1,2)).sum(-1)
        ps=((self.anchors@q)[self.block_ids]+self._sum(self.prefix,lut[:idx.split]))/self.den
        allrows=self._allrows;split=idx.split
        with nullcontext(self._reader) as rd:
            rd.cache.clear();rd.bytes=0;rd.requests=0
            def read(rows):
                a=rd.rows(rows.cpu().numpy())
                if a.size and a.max()>=self.books.shape[1]:raise ValueError("invalid codeword")
                return t.as_tensor(a,device=self.device)
            if mode in ("full","cached"):
                rows=allrows
                if mode=="cached":codes=self._suffix_cache
                else:
                    rd.f.seek(rd.offset);data=rd.f.read(rd.n*rd.width)
                    if len(data)!=rd.n*rd.width:raise IOError("short full read")
                    rd.bytes=len(data);rd.requests=1;a=np.frombuffer(data,np.uint8).reshape(rd.n,rd.width).copy()
                    if a.max()>=self.books.shape[1]:raise ValueError("invalid codeword")
                    codes=t.as_tensor(a,device=self.device)
            else:
                if mode=="approximate":rows,_=self._top(ps,allrows,min(n,candidate_budget))
                else:
                    seed,_=self._top(ps,allrows,min(n,max(k,100)))
                    sc=ps[seed]+self._sum(read(seed),lut[split:])/self.den[seed]
                    _,v=self._top(sc,seed,k);tau=v[-1]
                    radius=t.linalg.vector_norm(u[2*split:])*self.sn/self.den
                    amplitude=self._amplitude
                    # Large guard on cancellation and dot accumulation; relative
                    # to the backend's own arithmetic, not original FP16 features.
                    eps=1e-10 if self.precision=="float64" else 1e-4
                    guard=eps*(1+ps.abs()+radius+amplitude/self.den)
                    upper=ps+radius+guard+guard[seed].max()
                    rows=t.nonzero(upper>=tau).flatten()
                    if len(rows)<k:raise RuntimeError("invalid bound")
                codes=read(rows)
            score=ps[rows]+self._sum(codes,lut[split:])/self.den[rows]
            chosen,scores=self._top(score,rows,k);ids=self.order[chosen].cpu().numpy();scores=scores.cpu().numpy()
            t.cuda.synchronize(self.device)
            return SearchResult(np.stack([ids//idx.shape[1],ids%idx.shape[1]],axis=1),scores,len(rows),rd.bytes,rd.requests,mode,time.perf_counter()-start)


