"""Local affine midpoint compatibility of frozen discrete correspondence candidates.

A diagnostic, not novel local geometric matching in general. No target truth,
feature training, or global H. Coordinates in token units, source grid dense.
"""
import numpy as np

def local_affine_support(candidates,query,grid_shape=(48,48),radii=(2,4)):
    """Score every candidate with the best nondegenerate opposing neighbors.

    Each neighbor has the same fixed candidate budget K. A local affine map
    predicts both horizontal and vertical midpoints at the center. Require
    the two opposing displacement vectors to span nonzero area (>1 token²)
    and score exp(-sum(midpoint residual²)/2). Average two fixed radii.
    """
    c=np.asarray(candidates,float);q=np.asarray(query);h,w=grid_shape
    if (c.ndim!=3 or c.shape[0]!=h*w or c.shape[2]!=2 or not 1<=c.shape[1]<=2
        or not np.isfinite(c).all() or q.ndim!=1 or not np.issubdtype(q.dtype,np.integer)
        or np.any((q<0)|(q>=h*w)) or not radii or any(not isinstance(r,int) or r<=0 for r in radii)):
        raise ValueError("Invalid candidate grid/query/radii")
    y,x=np.divmod(q,w);m=max(radii)
    if np.any((x<m)|(x>=w-m)|(y<m)|(y>=h-m)):raise ValueError("Query outside common source-only interior")
    n=len(q);k=c.shape[1];center=c[q]
    values=np.zeros((n,k))
    for r in radii:
        # Cartesian pair options for opposing horizontal/vertical neighbors.
        l=c[q-r];right=c[q+r];up=c[q-r*w];down=c[q+r*w]
        hp=(l[:,:,None,:]+right[:,None,:,:]).reshape(n,k*k,2)/2
        hd=(right[:,None,:,:]-l[:,:,None,:]).reshape(n,k*k,2)
        vp=(up[:,:,None,:]+down[:,None,:,:]).reshape(n,k*k,2)/2
        vd=(down[:,None,:,:]-up[:,:,None,:]).reshape(n,k*k,2)
        area=np.abs(hd[:,:,None,0]*vd[:,None,:,1]-hd[:,:,None,1]*vd[:,None,:,0])
        eh=np.sum((center[:,:,None,:]-hp[:,None,:,:])**2,axis=-1)
        ev=np.sum((center[:,:,None,:]-vp[:,None,:,:])**2,axis=-1)
        score=np.exp(-.5*(eh[:,:,:,None]+ev[:,:,None,:]))
        score=np.where(area[:,None,:,:]>1.,score,0.)
        values+=score.max(axis=(2,3))
    return values/len(radii)

def choose_local(candidates,query,grid_shape=(48,48)):
    """Stable maximum geometry score; candidate 0 used only to break ties."""
    c=np.asarray(candidates,float);q=np.asarray(query)
    s=local_affine_support(c,q,grid_shape)
    ind=s.argmax(1)
    return c[q,ind],s[np.arange(len(q)),ind],ind
