"""Co-registered overlapping frozen feature tiles, no image-space deformation."""
import numpy as np

def overlap_indices(origin_a,origin_b,tile_shape,canvas_shape):
    """Row-major local indices for exact common global patch coordinates."""
    h,w=tile_shape;H,W=canvas_shape
    ay,ax=origin_a;by,bx=origin_b
    if min(ay,ax,by,bx)<0 or max(ay,by)+h>H or max(ax,bx)+w>W:
        raise ValueError("Tile exceeds canvas")
    y0=max(ay,by);y1=min(ay+h,by+h);x0=max(ax,bx);x1=min(ax+w,bx+w)
    y,x=np.mgrid[y0:y1,x0:x1]
    return ((y-ay)*w+x-ax).ravel(),((y-by)*w+x-bx).ravel(),(y*W+x).ravel()

def tile_weights(shape,taper=False):
    h,w=shape
    if min(h,w)<2:raise ValueError("Tile too small")
    if not taper:return np.ones(shape,float)
    # Half-sample sine-squared taper: strictly positive, no empty outer edge.
    return np.sin(np.pi*(np.arange(h)+.5)/h)[:,None]**2*np.sin(np.pi*(np.arange(w)+.5)/w)[None,:]**2

def stitch(tiles,canvas_shape,tile_shape,taper=False):
    """Weighted normalized overlap aggregation; no uncovered patch hidden."""
    from .projection import unit_rows
    h,w=tile_shape;H,W=canvas_shape
    c=next(iter(tiles.values())).shape[1]
    out=np.zeros((H,W,c),np.float64);weight=np.zeros((H,W))
    tw=tile_weights(tile_shape,taper)
    for (y,x),v in tiles.items():
        if v.shape!=(h*w,c) or y<0 or x<0 or y+h>H or x+w>W or not np.isfinite(v).all():
            raise ValueError("Invalid tile")
        out[y:y+h,x:x+w]+=v.reshape(h,w,c)*tw[:,:,None]
        weight[y:y+h,x:x+w]+=tw
    if np.any(weight<=0):raise ValueError("Uncovered patch")
    return unit_rows((out/weight[:,:,None]).reshape(-1,c)).astype(np.float32)

def fit_weighted_tile_field(n,a,b,d,weight):
    """Weighted connected graph solution, zero-mean gauge per component."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu
    a=np.asarray(a);b=np.asarray(b);d=np.asarray(d,float);weight=np.asarray(weight,float)
    if (a.ndim!=1 or b.shape!=a.shape or weight.shape!=a.shape or not np.issubdtype(a.dtype,np.integer)
        or not np.issubdtype(b.dtype,np.integer) or d.ndim!=2 or len(d)!=len(a)
        or not all(np.isfinite(v).all() for v in (d,weight)) or np.any(weight<=0)
        or np.any((a<0)|(a>=n)|(b<0)|(b>=n)|(a==b))):
        raise ValueError("Invalid tile graph")
    rw=np.sqrt(weight);i=np.arange(len(a));B=coo_matrix((np.r_[-rw,rw],(np.r_[i,i],np.r_[a,b])),shape=(len(a),n)).tocsr()
    L=(B.T@B).tocsc();rhs=B.T@(d*rw[:,None])
    count,labels=connected_components(L,directed=False)
    f=np.zeros((n,d.shape[1]));sizes=[]
    for k in range(count):
        ids=np.flatnonzero(labels==k);sizes.append(len(ids))
        if len(ids)<2:continue
        p=ids[1:]
        f[p]=splu(L[p,:][:,p].tocsc()).solve(rhs[p])
        f[ids]-=f[ids].mean(0)
    err=B@f-d*rw[:,None]
    return f,{"components":int(count),"min_component":min(sizes),"max_component":max(sizes),
              "relative_residual":float(np.linalg.norm(err)/max(1e-12,np.linalg.norm(d*rw[:,None])))}
