"""Label-free trace-contrast direction control (not a novelty claim)."""
import numpy as np

def trace_contrast_basis(nuisance_moment,content_moment,rank):
    """Top positive eigenspace of trace-normalized nuisance minus content moment.
    Both inputs are uncentered difference second moments on calibration only.
    Fixed trace normalization gives equal total mass; orthogonal removal is not
    a guarantee of retaining downstream information.
    """
    a=np.asarray(nuisance_moment,dtype=np.float64)
    b=np.asarray(content_moment,dtype=np.float64)
    if (a.ndim!=2 or a.shape[0]!=a.shape[1] or a.shape!=b.shape or
        not np.isfinite(a).all() or not np.isfinite(b).all() or
        isinstance(rank,bool) or not isinstance(rank,(int,np.integer)) or not 0<rank<a.shape[0]):
        raise ValueError("Expected finite same-size square moments and 0 < rank < channels")
    for m in (a,b):
        if not np.allclose(m,m.T,atol=1e-10,rtol=1e-10) or np.trace(m)<=0:
            raise ValueError("Moment must be symmetric with positive trace")
        if np.linalg.eigvalsh(m)[0]<-1e-10*np.trace(m):
            raise ValueError("Moment must be positive semidefinite")
    diff=a/np.trace(a)-b/np.trace(b)
    e,u=np.linalg.eigh(diff)
    if e[-rank]<=1e-12:
        raise ValueError("Insufficient positive contrast directions at requested rank")
    return u[:,-rank:].copy(),e[::-1].copy()
