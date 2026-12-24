"""Conservative continuous-strength ranking bounds for a fixed orthogonal projector.

Not a formal floating-point proof, not a correctness certificate. Query norm
is common to all candidates; interval is in t=2s-s² (monotone for 0<=s<=1).
"""
import numpy as np

def path_gaps(raw,projected_dot,target_energy,query_energy,anchors,centers,*,radius=2.,segments=8,tol=1e-10):
    a=np.asarray(raw,np.float64);b=np.asarray(projected_dot,np.float64)
    e=np.asarray(target_energy,np.float64);qe=np.asarray(query_energy,np.float64)
    p=np.asarray(anchors);c=np.asarray(centers,np.float64)
    if (a.ndim!=2 or b.shape!=a.shape or e.shape!=(a.shape[1],) or qe.shape!=(a.shape[0],)
        or p.shape!=(a.shape[0],) or not np.issubdtype(p.dtype,np.integer)
        or c.shape!=(a.shape[1],2) or not all(np.isfinite(x).all() for x in (a,b,e,qe,c))
        or np.any((p<0)|(p>=a.shape[1])) or np.any(p!=a.argmax(1))
        or np.any((e<0)|(e>=1-1e-12)) or np.any((qe<0)|(qe>=1-1e-12))
        or not np.isfinite(radius) or radius<0 or not isinstance(segments,int) or segments<1
        or not np.isfinite(tol) or tol<=0):
        raise ValueError("Invalid score factors, grid or residual norm")
    n=len(p);ar=np.arange(n)
    outside_exact=np.ones(a.shape,bool);outside_exact[ar,p]=False
    outside_basin=np.sum((c[None,:,:]-c[p,None,:])**2,axis=-1)>radius**2
    if not outside_basin.any(1).all():raise ValueError("No separated competitor")
    masks={"exact":outside_exact,"basin":outside_basin}
    def f(t):
        return (a-t*b)/np.sqrt(1-t*e)
    def margin(lo,hi,mask):
        return lo[ar,p]-np.max(np.where(mask,hi,-np.inf),axis=1)
    # For a valid stationary point derivative numerator vanishes there.
    eb=e*b
    stat=np.full(a.shape,-1.)
    np.divide(2*b-e*a,eb,out=stat,where=eb!=0)
    edges=np.linspace(0.,1.,segments+1)
    prev=f(0.);last=f(1.)
    out={}
    for tag,mask in masks.items():
        min_end=np.minimum(margin(prev,prev,mask),margin(last,last,mask))
        out[tag]={"endpoint_gap":min_end.copy(),"sample_gap":min_end.copy(),
                  "envelope_gap":np.full(n,np.inf),
                  "endpoint_agreement":~mask[ar,last.argmax(1)],
                  "sample_escape":mask[ar,last.argmax(1)].copy()}
    for left,right in zip(edges[:-1],edges[1:]):
        nxt=f(right)
        valid=(stat>left)&(stat<right)
        # Outside interval use left (no contribution beyond endpoint).
        extrema=f(np.where(valid,stat,left))
        lo=np.minimum(np.minimum(prev,nxt),extrema)
        hi=np.maximum(np.maximum(prev,nxt),extrema)
        winner=nxt.argmax(1)
        for tag,mask in masks.items():
            d=out[tag]
            d["sample_gap"]=np.minimum(d["sample_gap"],margin(nxt,nxt,mask))
            d["envelope_gap"]=np.minimum(d["envelope_gap"],margin(lo,hi,mask))
            d["sample_escape"]|=mask[ar,winner]
        prev=nxt
    for d in out.values():
        d["certified"]=d["envelope_gap"]>tol
        if np.any(d["certified"]&d["sample_escape"]):raise ArithmeticError("Inconsistent path bound")
        if np.any(d["envelope_gap"]>d["sample_gap"]+tol):raise ArithmeticError("Invalid envelope")
    return out
