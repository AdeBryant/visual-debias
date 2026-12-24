"""Frozen score-only candidate ordering. No ground truth or learned threshold."""
import numpy as np
from visual_debias.reliability import percentile_rank,separated_margin
from scripts.probe_reliability import reverse_rank

def ranked_proposals(maps,query,centers,gridxy):
    """Same grid candidates as uniform fit; sorting only, no proposal deletion."""
    outputs={};cache={}
    for name,score in maps.items():
        v=score[query];p=v.argmax(1);m=v[np.arange(len(query)),p]
        sep=separated_margin(v,gridxy,p,2.)
        # Reverse rank from already computed full matrix (not a new readout).
        sub=score[:,p].T
        val=sub[np.arange(len(query)),query]
        rr=1+(sub>val[:,None]).sum(1)+((sub==val[:,None])&(np.arange(len(centers))[None,:]<query[:,None])).sum(1)
        strong=percentile_rank(m)+percentile_rank(sep)+percentile_rank(-rr.astype(float))
        cache[name]=(p,m,strong)
        for key,priority in (("max",m),("strong",strong)):
            order=np.argsort(-priority,kind="stable")
            outputs[name+"_"+key+"_prosac"]=(centers[query[order]],centers[p[order]])
    # Anchor the existing winner against the other map, not fuse predictions.
    for anchor,other in (("raw","blank_full"),("raw","contrast_full"),("raw","random_full"),
                         ("blank_full","raw"),("contrast_full","raw"),("contrast_matched","raw"),("random_full","raw")):
        p,_,strong=cache[anchor]
        margin=separated_margin(maps[other][query],gridxy,p,2.)
        priority=strong+percentile_rank(margin)
        order=np.argsort(-priority,kind="stable")
        outputs[anchor+"_anchor_"+other+"_prosac"]=(centers[query[order]],centers[p[order]])
    return outputs
