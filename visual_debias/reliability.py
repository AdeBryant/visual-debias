"""Selective matching metrics and fixed-budget routing (label-free scores, labels for evaluation)."""
import numpy as np

def separated_margin(scores,centers,predicted_indices,radius=2.):
    """Score of selected token minus best token outside a fixed spatial disk."""
    a=np.asarray(scores,float);c=np.asarray(centers,float);p=np.asarray(predicted_indices)
    if (a.ndim!=2 or c.shape!=(a.shape[1],2) or p.shape!=(a.shape[0],) or
        not np.issubdtype(p.dtype,np.integer) or not np.isfinite(a).all() or
        not np.isfinite(c).all() or np.any((p<0)|(p>=a.shape[1])) or not np.isfinite(radius) or radius<0):
        raise ValueError("Invalid score map, candidate centers or radius")
    outside=np.sum((c[None,:,:]-c[p,None,:])**2,axis=2)>radius**2
    if not outside.any(1).all():raise ValueError("No spatially separated competitor")
    return a[np.arange(len(p)),p]-np.max(np.where(outside,a,-np.inf),axis=1)

def percentile_rank(values):
    """Tie-average ranks, larger values are more confident, range [0,1]."""
    v=np.asarray(values,float)
    if v.ndim!=1 or len(v)==0 or not np.isfinite(v).all():raise ValueError("Invalid confidence scores")
    _,ix,counts=np.unique(v,return_inverse=True,return_counts=True)
    ranks=(np.cumsum(counts)-(counts+1)/2)/max(1,len(v)-1)
    return ranks[ix]

def selective_risk(confidence,hit,groups,coverages=(.5,.75,.9,1.)):
    """Risk of unchanged predictions; exact floor counts and stable tie order."""
    c=np.asarray(confidence,float);h=np.asarray(hit,bool);g=np.asarray(groups)
    if c.ndim!=1 or h.shape!=c.shape or g.shape!=c.shape or not len(c) or not np.isfinite(c).all():
        raise ValueError("Inconsistent confidence, hit or group arrays")
    order=np.argsort(-c,kind="stable");bad=np.cumsum(~h[order])
    result={"n":len(c),"aurc":float(np.mean(bad/np.arange(1,len(c)+1))),"coverage":{}}
    for r in coverages:
        if not 0<r<=1:raise ValueError("Invalid coverage")
        n=max(1,int(np.floor(r*len(c))));keep=order[:n];hg=h[keep];gg=g[keep]
        gc=[float(np.sum(gg==v)/np.sum(g==v)) for v in np.unique(g)]
        gr=[float(1-hg[gg==v].mean()) for v in np.unique(gg)]
        result["coverage"][str(r)]={"accepted":n,"correct":int(hg.sum()),"risk":float(1-hg.mean()),
              "actual_coverage":n/len(c),"group_coverage_min":min(gc),"group_coverage_max":max(gc),
              "accepted_group_macro_risk":float(np.mean(gr))}
    return result

def routing_curve(priority,raw_hit,fallback_hit,changed,budgets=(.1,.25,.5,1.)):
    """Switch at same query budget; report repairs and regressions separately."""
    p=np.asarray(priority,float);a=np.asarray(raw_hit,bool);b=np.asarray(fallback_hit,bool);d=np.asarray(changed,bool)
    if p.ndim!=1 or not len(p) or any(v.shape!=p.shape for v in (a,b,d)) or not np.isfinite(p).all():
        raise ValueError("Invalid routing arrays")
    if np.any((a!=b)&~d):raise ValueError("Changed correctness with identical output")
    order=np.argsort(-p,kind="stable");result={}
    for r in budgets:
        if not 0<r<=1:raise ValueError("Invalid budget")
        n=max(1,int(np.floor(r*len(p))));idx=order[:n]
        fixes=int((~a[idx]&b[idx]).sum());harms=int((a[idx]&~b[idx]).sum())
        result[str(r)]={"attempts":n,"changed":int(d[idx].sum()),"fixes":fixes,"harms":harms,"net":fixes-harms,
                         "accuracy":float((a.sum()+fixes-harms)/len(p)),
                         "oracle_upper_net":min(n,int((~a&b).sum()))}
    return result

def within_pair_risk(confidence, hit, pairs, coverages=(.5,.75,.9,1.)):
    """Select equal per-pair fractions (floor, minimum one); include every pair."""
    c=np.asarray(confidence,float);h=np.asarray(hit,bool);p=np.asarray(pairs)
    if c.ndim!=1 or h.shape!=c.shape or p.shape!=c.shape or not len(c) or not np.isfinite(c).all():
        raise ValueError("Invalid pair arrays")
    groups=[np.flatnonzero(p==v) for v in np.unique(p)]
    orders=[idx[np.argsort(-c[idx],kind="stable")] for idx in groups]
    result={}
    for r in coverages:
        if not 0<r<=1:raise ValueError("Invalid coverage")
        kept=[h[o[:max(1,int(np.floor(r*len(o))))]] for o in orders]
        n=sum(len(k) for k in kept);correct=sum(int(k.sum()) for k in kept)
        result[str(r)]={"accepted":n,"correct":correct,"actual_coverage":n/len(c),
                       "risk":1-correct/n,"pair_macro_risk":float(np.mean([1-k.mean() for k in kept]))}
    return result
