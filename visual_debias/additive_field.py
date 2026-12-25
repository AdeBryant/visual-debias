"""Additive position fields: fit from aligned cross-view differences.

Based on an additive nuisance model, distinct from deleting channel subspaces.
Graph integrability enforces a shared zero-mean vector at each grid position.
Cross-view context may also change; the result is an estimate, not causal proof.
"""
import numpy as np

def translation_edges(shape,dy,dx):
    h,w=shape
    if not (isinstance(dx,int) and isinstance(dy,int)) or (dy==dx==0) or abs(dy)>=h or abs(dx)>=w:
        raise ValueError("Invalid integer translation")
    y,x=np.mgrid[:h,:w]
    ok=(y+dy>=0)&(y+dy<h)&(x+dx>=0)&(x+dx<w)
    a=(y*w+x)[ok];b=((y+dy)*w+x+dx)[ok]
    return a,b

def fit_field(n_positions,source,dest,differences):
    """Solve min || B f - differences ||² with f[dest]-f[source] and mean f=0.

    Requires scipy only when fitting; inference requires just NumPy.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    a=np.asarray(source);b=np.asarray(dest);d=np.asarray(differences,np.float64)
    if (not isinstance(n_positions,int) or n_positions<2 or a.ndim!=1 or b.shape!=a.shape
        or not np.issubdtype(a.dtype,np.integer) or not np.issubdtype(b.dtype,np.integer)
        or d.ndim!=2 or len(d)!=len(a) or not len(a) or not np.isfinite(d).all()
        or np.any((a<0)|(a>=n_positions)|(b<0)|(b>=n_positions)|(a==b))):
        raise ValueError("Invalid observations")
    idx=np.arange(len(a))
    B=coo_matrix((np.r_[-np.ones(len(a)),np.ones(len(a))],(np.r_[idx,idx],np.r_[a,b])),
                 shape=(len(a),n_positions)).tocsr()
    L=(B.T@B).tocsc()
    if connected_components(L,directed=False,return_labels=False)!=1:
        raise ValueError("Graph disconnected: relative field not identifiable")
    rhs=B.T@d
    f=np.zeros((n_positions,d.shape[1]),np.float64)
    f[1:]=splu(L[1:,1:]).solve(rhs[1:])
    f-=f.mean(0,keepdims=True)
    residual=B@f-d
    return f,{"relative_residual":float(np.linalg.norm(residual)/max(np.linalg.norm(d),1e-12)),
              "observation_rms":float(np.sqrt(np.mean(np.sum(d*d,1)))),
              "field_rms":field_rms(f)}

def field_rms(field):
    f=np.asarray(field,float)
    if f.ndim!=2 or not np.isfinite(f).all():raise ValueError("Invalid field")
    return float(np.sqrt(np.mean(np.sum(f*f,1))))

def match_field_rms(field,reference):
    n=field_rms(field)
    if n<=1e-12:raise ValueError("Cannot match a zero field")
    return np.asarray(field,float)*(field_rms(reference)/n)

def correct_field(features,field):
    from .projection import unit_rows
    f=unit_rows(features);b=np.asarray(field,float)
    if f.shape!=b.shape or b.ndim!=2 or not np.isfinite(b).all():raise ValueError("Mismatched field")
    return unit_rows(f-b,min_norm=1e-8)
