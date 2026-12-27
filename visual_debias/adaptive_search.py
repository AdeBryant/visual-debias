"""Exact-in-code-space adaptive suffix access for SpatialPQ, CPU reference.

The caller supplies an I/O profile (serial fixed latency + bytes/bandwidth).
Range coalescing follows the explicit cost, not feature labels or query
heuristics. The score certificate is unchanged. A reader callback is only for
a trusted immutable exact mirror of the already opened local suffix file.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import math,time
import numpy as np
from .spatial_pq import PAGE,_top,_lut_sum


@dataclass(frozen=True)
class IOProfile:
    request_seconds: float = 0.00001
    bytes_per_second: float = 500_000_000
    max_request_bytes: int = 8*1024*1024
    cache_bytes: int = 64*1024*1024
    small_full_bytes: int = 64*1024
    def __post_init__(self):
        if not math.isfinite(self.request_seconds) or self.request_seconds<0 or not math.isfinite(self.bytes_per_second) or self.bytes_per_second<=0:
            raise ValueError("invalid I/O cost profile")
        if (type(self.max_request_bytes)!=int or self.max_request_bytes<PAGE or self.max_request_bytes%PAGE
            or type(self.cache_bytes)!=int or self.cache_bytes<2*PAGE or self.cache_bytes%PAGE
            or type(self.small_full_bytes)!=int or self.small_full_bytes<0):
            raise ValueError("invalid request/cache budget")
    def cost(self,bytes_,requests):
        return bytes_/self.bytes_per_second+requests*self.request_seconds


def plan_page_ranges(pages,file_size,profile:IOProfile,*,coalesce=True):
    """Return (start,length) byte intervals. Sorted unique required pages.

    Greedy bridge of a gap iff additional transfer costs <= a saved request.
    Optimal additive serial I/O cost without a span cap; with cap it is a
    bounded greedy plan, not a claimed global optimum. Last page is clipped.
    """
    if type(file_size)!=int or file_size<=0:raise ValueError("invalid file size")
    pp=np.asarray(pages)
    if pp.ndim!=1 or (len(pp) and not np.issubdtype(pp.dtype,np.integer)):raise ValueError("page ids must be integers")
    pp=np.unique(pp.astype(np.int64))
    if np.any(pp<0) or np.any(pp>(file_size-1)//PAGE):raise ValueError("page outside file")
    if not len(pp):return []
    limit=profile.max_request_bytes//PAGE
    saved=profile.request_seconds*profile.bytes_per_second if coalesce else 0.
    runs=[];a=b=int(pp[0])
    for v in pp[1:]:
        v=int(v);gap=(v-b-1)*PAGE
        if v-a+1<=limit and gap<=saved:b=v
        else:runs.append((a*PAGE,min((b+1)*PAGE,file_size)-a*PAGE));a=b=v
    runs.append((a*PAGE,min((b+1)*PAGE,file_size)-a*PAGE))
    if coalesce and saved>0:
        separate=plan_page_ranges(pp,file_size,profile,coalesce=False)
        if profile.cost(sum(n for _,n in separate),len(separate)) < profile.cost(sum(n for _,n in runs),len(runs)):
            return separate
    return runs


@dataclass
class AdaptiveResult:
    coordinates: np.ndarray
    scores: np.ndarray
    candidate_count: int
    read_bytes: int
    range_requests: int
    elapsed_seconds: float
    route: str
    predicted_io_seconds: float


class _RangeReader:
    def __init__(self,index,profile,read_at=None,*,coalesce=True):
        self.p=profile;self.coalesce=coalesce
        self.offset=int(index.suffix.offset);self.n,self.width=index.suffix.shape
        self.size=int((index.path/"suffix.npy").stat().st_size)
        if self.width>PAGE or self.offset+self.n*self.width>self.size:raise ValueError("invalid suffix layout")
        self.f=None
        if read_at is None:
            self.f=(index.path/"suffix.npy").open("rb",buffering=0)
            def local(pos,n):
                self.f.seek(pos);return self.f.read(n)
            self.read_at=local
        else:self.read_at=read_at
        self.cache=OrderedDict();self.bytes=0;self.requests=0
    def close(self):
        if self.f is not None:self.f.close()
        self.cache.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def _read(self,offset,n):
        if not (0<=offset<self.size and 0<n<=self.p.max_request_bytes and offset+n<=self.size):raise ValueError("invalid byte range")
        b=self.read_at(offset,n)
        if not isinstance(b,bytes) or len(b)!=n:raise IOError("short or non-bytes range")
        self.bytes+=n;self.requests+=1;return b
    def _pages(self,rows):
        starts=rows*self.width+self.offset
        return np.unique(np.r_[starts//PAGE,(starts+self.width-1)//PAGE])
    def plan(self,rows):
        pp=self._pages(rows)
        return plan_page_ranges([int(i) for i in pp if int(i) not in self.cache],self.size,self.p,coalesce=self.coalesce)
    def full_cost(self):
        return self.p.cost(self.n*self.width,math.ceil(self.n*self.width/self.p.max_request_bytes))
    def full(self):
        total=self.n*self.width
        if total<=self.p.max_request_bytes:
            return np.frombuffer(self._read(self.offset,total),np.uint8).reshape(self.n,self.width)
        out=np.empty(total,np.uint8)
        for s in range(0,total,self.p.max_request_bytes):
            want=min(self.p.max_request_bytes,total-s)
            out[s:s+want]=np.frombuffer(self._read(self.offset+s,want),np.uint8)
        return out.reshape(self.n,self.width)
    def _remember(self,p,b):
        self.cache[p]=b;self.cache.move_to_end(p)
        while len(self.cache)>self.p.cache_bytes//PAGE:self.cache.popitem(last=False)
    def _batch_rows(self,rows):
        pages=self._pages(rows);active={}
        for p in pages:
            p=int(p)
            if p in self.cache:active[p]=self.cache[p];self.cache.move_to_end(p)
        missing=[int(p) for p in pages if int(p) not in active]
        need=set(missing)
        for p,n in plan_page_ranges(missing,self.size,self.p,coalesce=self.coalesce):
            b=self._read(p,n)
            for j in range(0,n,PAGE):
                page=(p+j)//PAGE;data=b[j:j+PAGE].ljust(PAGE,b"\0")
                if page in need:active[page]=data
                self._remember(page,data)
        if len(active)!=len(pages):raise RuntimeError("incomplete page plan")
        buf=np.frombuffer(b"".join(active[int(p)] for p in pages),np.uint8)
        starts=rows*self.width+self.offset
        ptr=np.searchsorted(pages,starts//PAGE)*PAGE+starts%PAGE
        return buf[ptr[:,None]+np.arange(self.width)[None,:]].copy()
    def rows(self,rows):
        rows=np.asarray(rows,dtype=np.int64)
        if rows.ndim!=1 or np.any(rows<0) or np.any(rows>=self.n):raise ValueError("row out of range")
        if not len(rows):return np.empty((0,self.width),np.uint8)
        cap=self.p.cache_bytes//PAGE
        if len(self._pages(rows))<=cap:return self._batch_rows(rows)
        # Oversized working set: process contiguous row-order chunks, preserving
        # caller order. Each record spans at most two pages.
        order=np.argsort(rows,kind="stable");out=np.empty((len(rows),self.width),np.uint8)
        chunk=max(1,cap//2)
        for i in range(0,len(order),chunk):
            ids=order[i:i+chunk];out[ids]=self._batch_rows(rows[ids])
        return out


def _query_state(index,query,need_upper=True):
    if index._closed or index.roi_only:raise ValueError("search-enabled open index required")
    q=np.asarray(query,dtype=np.float64)
    if q.shape!=(index.shape[2],) or not np.isfinite(q).all():raise ValueError("invalid query")
    nn=np.linalg.norm(q)
    if not np.isfinite(nn) or nn<=1e-12:raise ValueError("invalid query")
    q=q/nn
    basis=index.codec.basis.astype(np.float64);books=index.codec.books.astype(np.float64)
    u=q@basis;lut=np.sum(books*u.reshape(index.codec.groups,1,2),axis=-1,dtype=np.float64)
    den=np.asarray(index.bounds[:,0],dtype=np.float64)
    anchor=index.anchors.astype(np.float64)@q
    ps=(anchor[index.block_ids]+_lut_sum(index.prefix,lut[:index.split]))/den
    if not need_upper:return ps,None,lut[index.split:],den
    sn=np.asarray(index.bounds[:,1],dtype=np.float64)
    radius=np.linalg.norm(u[index.split*2:])*sn/den
    amplitude=np.linalg.norm(books,axis=-1).max(axis=1).sum()+np.linalg.norm(index.anchors.astype(np.float64),axis=1).max()+1.
    guard=1e-10*(1+np.abs(ps)+radius+amplitude/den)
    upper=np.nextafter(ps+radius+guard+guard.max(),np.inf)
    return ps,upper,lut[index.split:],den


class AdaptiveSearcher:
    """Single-index CPU query. Full/certified/adaptive use identical scores.

    read_at(offset,length) must supply bytes from the exact immutable suffix
    already verified/opened in index. This hook is not a remote manifest or
    remote integrity/authentication API. User controls profile and read source.
    """
    def __init__(self,index,profile=None,*,read_at=None):
        self.index=index;self.profile=profile or IOProfile();self.read_at=read_at
    def search(self,query,k=10,*,mode="adaptive",minimum_score=None):
        if mode not in ("full","certified","adaptive"):raise ValueError("invalid mode")
        idx=self.index;n=len(idx.prefix)
        if type(k)!=int or not 1<=k<=n:raise ValueError("invalid k")
        threshold=-np.inf if minimum_score is None else float(minimum_score)
        if np.isnan(threshold):raise ValueError("invalid threshold")
        start=time.perf_counter()
        small_full=(mode=="adaptive" and idx.suffix.size<=min(self.profile.small_full_bytes,self.profile.cache_bytes))
        ps,upper,lut,den=_query_state(idx,query,need_upper=(mode!="full" and (not small_full or minimum_score is not None)))
        route=mode
        with _RangeReader(idx,self.profile,self.read_at,coalesce=(mode=="adaptive")) as rd:
            # The external threshold is a real scored kth result, and equality
            # must be kept for deterministic cross-scene ordering.
            possible=np.flatnonzero(upper>=threshold) if upper is not None else np.arange(n,dtype=np.int64)
            if mode!="full" and not len(possible):rows=possible;scores=np.empty(0,np.float64);route="pruned";evaluated=0
            else:
                if mode=="full" or small_full:
                    rows=np.arange(n,dtype=np.int64);codes=rd.full();route="full"
                else:
                    seed,_=_top(ps[possible],possible,min(len(possible),max(k,100)),idx.order)
                    p=rd.plan(seed)
                    first_cost=self.profile.cost(sum(b for _,b in p),len(p))
                    if mode=="adaptive" and rd.n*rd.width<=self.profile.cache_bytes and first_cost>=rd.full_cost():
                        rows=np.arange(n,dtype=np.int64);codes=rd.full();route="full_before_seed"
                    else:
                        exact=ps[seed]+_lut_sum(rd.rows(seed),lut)/den[seed]
                        if len(seed)>=k:
                            _,ss=_top(exact,seed,k,idx.order);threshold=max(threshold,float(ss[-1]))
                        rows=np.flatnonzero(upper>=threshold)
                        if mode=="adaptive":
                            pp=rd.plan(rows);cost=self.profile.cost(sum(b for _,b in pp),len(pp))
                            if rd.n*rd.width<=self.profile.cache_bytes and cost>=rd.full_cost():
                                # Whole suffix read may be cheaper than any remaining range.
                                codes=rd.full()[rows];route="stream_candidates"
                            else:codes=rd.rows(rows);route="coalesced"
                        else:codes=rd.rows(rows)
                scores=ps[rows]+_lut_sum(codes,lut)/den[rows]
                evaluated=len(rows)
                # Upper-bound filtering may return fewer than local k only
                # with an externally supplied global score threshold.
                if minimum_score is not None:
                    keep=scores>=float(minimum_score);rows=rows[keep];scores=scores[keep]
            count=len(rows)
            if count:
                chosen,scores=_top(scores,rows,min(k,count),idx.order);ids=idx.order[chosen]
                coordinates=np.stack([ids//idx.shape[1],ids%idx.shape[1]],axis=1)
            else:coordinates=np.empty((0,2),np.int64)
            return AdaptiveResult(coordinates,scores,evaluated,rd.bytes,rd.requests,time.perf_counter()-start,route,self.profile.cost(rd.bytes,rd.requests))


    def _resident_search(self,query,k,suffix):
        """Exact compressed-domain search on a trusted already resident suffix."""
        idx=self.index;n=len(idx.prefix);start=time.perf_counter()
        if type(k)!=int or not 1<=k<=n:raise ValueError("invalid k")
        full=idx.suffix.size<=self.profile.small_full_bytes
        ps,upper,lut,den=_query_state(idx,query,need_upper=not full)
        if full:rows=np.arange(n,dtype=np.int64);route="resident_full"
        else:
            seed,_=_top(ps,np.arange(n),min(n,max(k,100)),idx.order)
            exact=ps[seed]+_lut_sum(suffix[seed],lut)/den[seed]
            _,ss=_top(exact,seed,k,idx.order)
            rows=np.flatnonzero(upper>=ss[-1]);route="resident_certified"
            if len(rows)<k:raise RuntimeError("invalid certificate or index")
        scores=ps[rows]+_lut_sum(suffix[rows],lut)/den[rows]
        chosen,scores=_top(scores,rows,k,idx.order);ids=idx.order[chosen]
        return AdaptiveResult(np.stack([ids//idx.shape[1],ids%idx.shape[1]],axis=1),scores,len(rows),0,0,time.perf_counter()-start,route,0.)

    def search_batch(self,queries,k=10,*,cache_policy="adaptive"):
        """Serial query batch; optional budgeted whole-suffix residency.

        Adaptive policy starts with exact adaptive search and estimates
        future I/O cost from completed queries only. When remaining predicted
        cost exceeds 1.25× the one-time suffix pull cost, and at least two
        queries remain, it caches the suffix if the explicit cache budget
        can hold it. This is an amortization heuristic, not a guarantee for
        changing workloads. Resident score evaluation still uses the certificate.
        One-time cache transfer and CPU time are included in the batch result.
        """
        q=np.asarray(queries)
        if q.ndim!=2 or len(q)<1 or q.shape[1]!=self.index.shape[2]:raise ValueError("expected nonempty N × C queries")
        if cache_policy not in ("adaptive","never","always"):raise ValueError("invalid cache policy")
        if self.index._closed or self.index.roi_only:raise ValueError("search-enabled open index required")
        if type(k)!=int or not 1<=k<=len(self.index.prefix):raise ValueError("invalid k")
        nbytes=int(self.index.suffix.size)
        feasible=nbytes<=self.profile.cache_bytes
        if cache_policy=="always" and not feasible:raise ValueError("suffix exceeds cache budget")
        start=time.perf_counter();suffix=None;results=[];observed=[]
        warm_bytes=warm_reads=0;warm_seconds=0.;cached_after=None
        for i,query in enumerate(q):
            # Cost measured/predicted from previous nonresident queries only.
            remaining=len(q)-i
            pull_cost=self.profile.cost(nbytes,math.ceil(nbytes/self.profile.max_request_bytes))
            should=cache_policy=="always" or (cache_policy=="adaptive" and feasible and observed and remaining>=2 and remaining*np.mean(observed)>1.25*pull_cost)
            if suffix is None and should:
                t=time.perf_counter()
                with _RangeReader(self.index,self.profile,self.read_at) as reader:
                    suffix=reader.full();warm_bytes=reader.bytes;warm_reads=reader.requests
                warm_seconds=time.perf_counter()-t;cached_after=i
            if suffix is None:
                r=self.search(query,k,mode="adaptive");observed.append(r.predicted_io_seconds)
            else:r=self._resident_search(query,k,suffix)
            results.append(r)
        return BatchResult(tuple(results),sum(r.read_bytes for r in results)+warm_bytes,
             sum(r.range_requests for r in results)+warm_reads,time.perf_counter()-start,
             cached_after,warm_bytes,warm_reads,warm_seconds,cache_policy)


@dataclass
class BatchResult:
    results: tuple
    read_bytes: int
    range_requests: int
    elapsed_seconds: float
    cached_after_queries: int|None
    cache_load_bytes: int
    cache_load_requests: int
    cache_load_seconds: float
    cache_policy: str


@dataclass
class CollectionResult:
    scenes: tuple
    coordinates: np.ndarray
    scores: np.ndarray
    read_bytes: int
    range_requests: int
    candidate_count: int
    scenes_pruned: int
    elapsed_seconds: float
    routes: dict


class CollectionSearcher:
    """Exact global top-k across a local immutable shared-dictionary collection.

    The LRU limits simultaneously opened scene indexes (mmap and coordinate
    metadata, not full dense feature arrays). Default verification follows the
    collection's setting; re-open verifies again when verify=True. Never pass
    verify=False for untrusted or mutable storage. Each query is serial.
    """
    def __init__(self,collection,profile=None,*,max_open_scenes=4):
        if type(max_open_scenes)!=int or max_open_scenes<1:raise ValueError("positive open scene limit")
        self.collection=collection;self.profile=profile or IOProfile();self.max_open_scenes=max_open_scenes;self.indexes=OrderedDict();self.closed=False
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def close(self):
        for idx in self.indexes.values():idx.close()
        self.indexes.clear();self.closed=True
    def _index(self,name):
        if self.closed:raise ValueError("collection searcher closed")
        if name in self.indexes:self.indexes.move_to_end(name);return self.indexes[name]
        if len(self.indexes)>=self.max_open_scenes:self.indexes.popitem(last=False)[1].close()
        self.indexes[name]=self.collection.open_index(name)
        return self.indexes[name]
    def search(self,query,k=10,*,mode="adaptive",global_prune=True):
        if self.closed:raise ValueError("collection searcher closed")
        if type(k)!=int or k<1:raise ValueError("positive k required")
        start=time.perf_counter();best=[];read=requests=candidates=pruned=0;routes={};total=0
        for name in sorted(self.collection.names):
            idx=self._index(name);n=len(idx.prefix);total+=n
            # Full is independent oracle; other modes may use the actual global
            # kth score from prior scenes. Tie handling is name then raster.
            threshold=best[-1][0] if global_prune and mode!="full" and len(best)==k else None
            r=AdaptiveSearcher(idx,self.profile).search(query,min(k,n),mode=mode,minimum_score=threshold)
            read+=r.read_bytes;requests+=r.range_requests;candidates+=r.candidate_count
            if r.route=="pruned":pruned+=1
            routes[name]=r.route
            best.extend((float(s),name,int(y),int(x)) for s,(y,x) in zip(r.scores,r.coordinates))
            best.sort(key=lambda z:(-z[0],z[1],z[2],z[3]));best=best[:k]
        if k>total or len(best)!=k:raise ValueError("k exceeds collection rows or incomplete result")
        return CollectionResult(tuple(z[1] for z in best),np.array([(z[2],z[3]) for z in best],np.int64),
                                np.array([z[0] for z in best],np.float64),read,requests,candidates,pruned,time.perf_counter()-start,routes)
