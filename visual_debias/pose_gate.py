"""Unlabeled pair-level orientation proxies, not a pose estimator."""
import numpy as np

def mutual_stats(x,z,centers):
    """Mean unit-vector Euclidean distance for mutual nearest tokens (all tokens)."""
    x=np.asarray(x,float);z=np.asarray(z,float);c=np.asarray(centers,float)
    if x.ndim!=2 or z.shape!=x.shape or c.shape!=(len(x),2) or not all(np.isfinite(v).all() for v in (x,z,c)):
        raise ValueError("Invalid embeddings or centers")
    if not np.allclose(np.linalg.norm(x,axis=1),1.,atol=1e-7) or not np.allclose(np.linalg.norm(z,axis=1),1.,atol=1e-7):
        raise ValueError("Expected unit embeddings")
    s=x@z.T;p=s.argmax(1);r=s.argmax(0)
    q=np.flatnonzero(r[p]==np.arange(len(x)))
    if not len(q):raise ArithmeticError("No mutual match")
    d=np.sqrt(np.maximum(0.,2-2*np.clip(s[q,p[q]],-1.,1.)))
    sx=c[q,0];tx=c[p[q],0];a=sx-sx.mean();b=tx-tx.mean()
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    corr=float(a@b/denom) if denom>1e-12 else 0.
    return {"distance":float(d.mean()),"count":len(q),"horizontal_corr":corr}

def pose_switches(raw,horiz,vert):
    """Frozen sign gates: raw default, no ground-truth input."""
    h=raw["distance"]-horiz["distance"];v=raw["distance"]-vert["distance"]
    tol=1e-10
    return {"horizontal":h>tol,"vertical":v>tol,"horizontal_specific":h>tol and h>v+tol,
            "negative_corr":raw["horizontal_corr"]<-tol,"h_gain":h,"v_gain":v}
