"""Blind registration proposals and common-reference evaluation."""
import numpy as np
from .geometry import transform_points

def source_interior(grid_shape=(48,48),margin=5):
    h,w=grid_shape
    if min(h,w)<=2*margin or margin<0:raise ValueError("Empty source interior")
    y,x=np.mgrid[:h,:w]
    return np.flatnonzero(((x>=margin)&(x<w-margin)&(y>=margin)&(y<h-margin)).ravel())

def overlap_grid(homography,size=768,count=21,margin=16):
    """Ground-truth-dependent grid for evaluation ONLY, not proposals."""
    xy=np.linspace(margin,size-1-margin,count)
    xx,yy=np.meshgrid(xy,xy);p=np.column_stack((xx.ravel(),yy.ravel()))
    mapped=transform_points(p,homography)
    valid=((mapped>=margin)&(mapped<=size-1-margin)).all(1)
    if valid.sum()<4:raise ValueError("Insufficient reference overlap")
    return p[valid],mapped[valid]

def reference_transfer(estimate,truth,size=768):
    """Forward/backward common overlap transfer; any invalid map is failure."""
    try:
        h=np.asarray(estimate,float)
        if h.shape!=(3,3) or not np.isfinite(h).all():raise ValueError("Bad estimate")
        norm=np.max(np.abs(h))
        if norm<=0:raise ValueError("Zero estimate")
        h=h/norm
        if not np.isfinite(h).all() or np.linalg.matrix_rank(h)<3:raise ValueError("Singular estimate")
        inv=np.linalg.inv(h);ti=np.linalg.inv(truth)
        p,q=overlap_grid(truth,size);r,s=overlap_grid(ti,size)
        e1=np.linalg.norm(transform_points(p,h)-q,axis=1)
        e2=np.linalg.norm(transform_points(r,inv)-s,axis=1)
        e=np.concatenate([e1,e2])
        if not np.isfinite(e).all():raise ValueError("Invalid transfer")
        return {"status":"valid","n_forward":len(e1),"n_backward":len(e2),"mean":float(e.mean()),
                "median":float(np.median(e)),"p90":float(np.quantile(e,.9)),
                "success8":bool(np.quantile(e,.9)<=8.),"success16":bool(np.quantile(e,.9)<=16.)}
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        return {"status":"failed","mean":None,"median":None,"p90":None,"success8":False,"success16":False}

def spread(points,size=768):
    p=np.asarray(points,float)
    if not len(p):return {"distinct":0,"tiles":0}
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all():raise ValueError("Invalid points")
    c=np.clip(np.floor(p/(size/4)).astype(int),0,3)
    return {"distinct":int(len(np.unique(p,axis=0))),"tiles":int(len(np.unique(c,axis=0)))}

def reference_inliers(src,dst,truth,threshold=8.):
    """Reference inlier definition at same forward pixel threshold as fitting."""
    src=np.asarray(src,float);dst=np.asarray(dst,float)
    if len(src)==0:return np.zeros(0,bool)
    e=np.linalg.norm(transform_points(src,truth)-dst,axis=1)
    return e<=threshold
