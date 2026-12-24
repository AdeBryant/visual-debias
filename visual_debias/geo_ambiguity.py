"""Evaluation-only repeated-part ambiguity metrics. No target-label score routing."""
import numpy as np

def group_siblings(part_id,visible,groups):
    group=next((g for g in groups if part_id in g),())
    return [j for j in group if j!=part_id and visible.get(str(j)) is not None]

def geometry_example(score,centers,truth,siblings,threshold):
    """Unrestricted predicted point and diagnostic labeled-sibling competition.

    Score rows have all grid candidates. Annotation candidates are used ONLY
    for diagnostic evaluation, never for the actual grid prediction.
    """
    s=np.asarray(score,float);c=np.asarray(centers,float);t=np.asarray(truth,float)
    other=np.asarray(siblings,float).reshape(-1,2)
    if s.ndim!=1 or c.shape!=(len(s),2) or t.shape!=(2,) or not np.isfinite(s).all() or threshold<=0:
        raise ValueError("Invalid semantic observation")
    pred=c[s.argmax()]
    hit=bool(np.linalg.norm(pred-t)<=threshold)
    othdist=np.linalg.norm(other-pred,axis=1)
    sibling_only=bool(not hit and np.any(othdist<=threshold))
    # Group oracle: candidate lattice tokens nearest to supplied labeled parts.
    if len(other):
        gt=np.vstack((t,other))
        near=np.argmin(np.sum((gt[:,None,:]-c[None,:,:])**2,axis=2),axis=1)
        unique=bool(np.sum(near==near[0])==1)
        oracle=None if not unique else bool(s[near[0]]>np.max(s[near[1:]]))
        separated=bool(np.all(np.linalg.norm(other-t,axis=1)>2*threshold))
    else:oracle=None;separated=False
    return {"hit":hit,"sibling_only":sibling_only,"oracle_group":oracle,"separated":separated}
