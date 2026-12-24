"""Local geometry gate on fixed raw and two-map candidate budgets."""
import numpy as np
from visual_debias.local_geometry import choose_local

PAIRS=(("raw","blank_full"),("raw","contrast_full"),("raw","contrast_matched"),("raw","random_full"))

def local_proposals(maps,query,centers,gridxy):
    pred={k:v.argmax(1) for k,v in maps.items()}
    g=int(np.sqrt(len(gridxy)));assert g*g==len(gridxy)
    out={};info={}
    arms=[(k,) for k in maps]+list(PAIRS)
    for arm in arms:
        key="_".join(arm)
        ids=np.stack([pred[k] for k in arm],axis=1)
        c=gridxy[ids]
        p,s,choice=choose_local(c,query,(g,g))
        chosen=ids[query,choice]
        np.testing.assert_allclose(p,gridxy[chosen])
        order=np.argsort(-s,kind="stable")
        out[key+"_local_grid"]=(centers[query],centers[chosen])
        out[key+"_local_prosac"]=(centers[query[order]],centers[chosen[order]])
        info[key]={"budget":len(arm),"distinct_two":int((ids[query,0]!=ids[query,-1]).sum()),
                   "changed_from_first":int((chosen!=ids[query,0]).sum()),"mean_support":float(s.mean()),
                   "zero_support":int((s==0).sum())}
    return out,info
