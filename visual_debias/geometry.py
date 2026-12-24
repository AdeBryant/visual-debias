"""Patch-grid geometry metrics with integer pixel-center coordinates."""
import numpy as np

def transform_points(points, homography):
    p=np.asarray(points,dtype=np.float64)
    h=np.asarray(homography,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=2 or h.shape!=(3,3) or not np.isfinite(p).all() or not np.isfinite(h).all():
        raise ValueError("Expected finite Nx2 points and 3x3 homography")
    z=np.column_stack((p,np.ones(len(p))))@h.T
    if np.any(np.abs(z[:,2])<1e-12):
        raise ValueError("Point at infinity")
    return z[:,:2]/z[:,2:]

def resize_map(original_size,resized_size,offset=(0.,0.)):
    """Integer-center map x' = s*(x+.5)-.5 + crop/pad offset."""
    w,h=map(float,original_size);ww,hh=map(float,resized_size)
    ox,oy=offset
    if min(w,h,ww,hh)<=0 or not np.isfinite([w,h,ww,hh,ox,oy]).all():
        raise ValueError("Image sizes must be finite and positive")
    sx,sy=ww/w,hh/h
    return np.array([[sx,0,(sx-1)/2+ox],[0,sy,(sy-1)/2+oy],[0,0,1.]])

def grid_oracle(truth,centers,predicted_indices):
    """Return errors on fixed allowed center lattice, independent of matcher."""
    t=np.asarray(truth,float);c=np.asarray(centers,float);idx=np.asarray(predicted_indices)
    if t.ndim!=2 or c.ndim!=2 or t.shape[1]!=2 or c.shape[1]!=2 or len(c)==0:
        raise ValueError("Expected nonempty allowed centers and Nx2 truth")
    if not np.isfinite(t).all() or not np.isfinite(c).all() or idx.shape!=(len(t),) or not np.issubdtype(idx.dtype,np.integer) or np.any((idx<0)|(idx>=len(c))):
        raise ValueError("Invalid points or center indices")
    dist=np.linalg.norm(t[:,None,:]-c[None,:,:],axis=2)
    return dist[np.arange(len(t)),idx],dist.min(1)

def summarize_geometry(errors,oracle,thresholds=(3,8,16)):
    e=np.asarray(errors,float);o=np.asarray(oracle,float)
    if e.shape!=o.shape or e.ndim!=1 or len(e)==0 or not np.isfinite(e).all() or not np.isfinite(o).all() or np.any(o<0) or np.any(e<o-1e-8):
        raise ValueError("Invalid geometry errors")
    excess=np.maximum(e-o,0.)
    out={"n":len(e),"mean_error":float(e.mean()),"median_error":float(np.median(e)),
         "mean_oracle":float(o.mean()),"median_excess":float(np.median(excess)),
         "p90_excess":float(np.quantile(excess,.9))}
    for r in thresholds:
        if not np.isfinite(r) or r<=0:raise ValueError("Invalid tolerance")
        reach=o<=r+1e-9;hit=e<=r+1e-9
        out[str(r)]={"reachable_fraction":float(reach.mean()),"hit":float(hit.mean()),
                     "conditional_hit":float(hit[reach].mean()) if reach.any() else None}
    return out
