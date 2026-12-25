"""Evaluator-side identity-aware retrieval with absent queries.

Scores are computed by the caller from features alone. Physical keys are
withheld coordinates used exclusively to grade ranked occurrences.
"""
import numpy as np

def score_gallery(scores,query_keys,gallery_keys):
    scores=np.asarray(scores)
    q=np.asarray(query_keys);g=np.asarray(gallery_keys)
    if (scores.ndim!=2 or q.shape!=(scores.shape[0],3) or g.shape!=(scores.shape[1],3)
            or not len(q) or not len(g) or not np.isfinite(scores).all()
            or not np.issubdtype(q.dtype,np.integer) or not np.issubdtype(g.dtype,np.integer)):
        raise ValueError("Expected finite Q×G scores and integer (scene,row,col) evaluation keys")
    # Ranking is explicitly independent of evaluation keys.
    pred=scores.argmax(1);top=scores[np.arange(len(q)),pred]
    margin=top-np.partition(scores,-2,axis=1)[:,-2] if len(g)>1 else np.full(len(q),np.nan)
    truth=np.all(q[:,None,:]==g[None,:,:],axis=2)
    ntrue=truth.sum(1)
    correct=truth[np.arange(len(q)),pred]
    best_true=np.max(np.where(truth,scores,-np.inf),axis=1)
    best_false=np.max(np.where(~truth,scores,-np.inf),axis=1)
    return {"top":top,"margin":margin,"ntrue":ntrue,"correct":correct,
            "wrong_same":~correct&(q[:,0]==g[pred,0]),
            "best_true":best_true,"best_false":best_false}

def choose_threshold(negative_scores,alpha=.05):
    """One threshold, max of empirical quantiles by negative group.

    Accept strictly greater. Each group's training false-accept fraction is at
    most alpha; this is not a held-out or distribution-free guarantee.
    """
    if not 0<alpha<1 or not negative_scores:raise ValueError("Invalid alpha/groups")
    ts=[]
    for values in negative_scores:
        x=np.sort(np.asarray(values,float))
        if x.ndim!=1 or not len(x) or not np.isfinite(x).all():raise ValueError("Empty or invalid negative group")
        ts.append(float(x[int(np.ceil((1-alpha)*len(x)))-1]))
    return max(ts)

def summarize(records,roles,threshold):
    """Roles are fixed evaluator-side: 0 present, 1 near absent, 2 far absent, 3 cross-scene absent."""
    role=np.asarray(roles)
    ntrue=records["ntrue"];ok=records["correct"];accept=records["top"]>threshold
    if len(role)!=len(ntrue) or not np.all(np.isin(role,(0,1,2,3))) or not np.array_equal(role==0,ntrue>0):
        raise ValueError("Query role does not match gallery identity support")
    def frac(v,mask):
        return float(v[mask].mean()) if mask.any() else None
    def mean(v,mask):
        mask=mask&np.isfinite(v)
        return float(v[mask].mean()) if mask.any() else None
    pos=role==0
    result={"n_positive":int(pos.sum()),"n_positive_single":int((pos&(ntrue==1)).sum()),
            "n_positive_multiple":int((pos&(ntrue>1)).sum()),
            "rank1":frac(ok,pos),"accepted_correct":frac(ok&accept,pos),"accepted_wrong":frac(~ok&accept,pos),
            "wrong_same_source":frac(records["wrong_same"],pos),"wrong_other_source":frac(~ok&~records["wrong_same"],pos),
            "rank1_single":frac(ok,pos&(ntrue==1)),"rank1_multiple":frac(ok,pos&(ntrue>1)),
            "top2_margin_single":mean(records["margin"],pos&(ntrue==1)),
            "top2_margin_multiple":mean(records["margin"],pos&(ntrue>1)),
            "best_true_mean":mean(records["best_true"],pos),"best_false_mean":mean(records["best_false"],pos)}
    for r,name in ((1,"near_absent"),(2,"far_absent"),(3,"other_absent")):
        mask=role==r;result["n_"+name]=int(mask.sum());result["false_accept_"+name]=frac(accept,mask);result["max_score_"+name]=mean(records["top"],mask)
    return result
