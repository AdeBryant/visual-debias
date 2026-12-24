"""Unsupervised confidence and selection diagnostic: fixed raw vs blank outputs.
No fitted thresholds, holdout or test; two fixed category folds.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib,json
from pathlib import Path
import sys,time
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids
from visual_debias.reliability import separated_margin,percentile_rank,selective_risk,routing_curve
SIZE=768;G=48;C=384;RANK=20;SEED=20261225

def reverse_rank(q,t,indices,pred):
    # Rank of supplied source query among all source tokens using predicted target.
    scores=t[pred]@q.T
    val=scores[np.arange(len(indices)),indices]
    greater=(scores>val[:,None]).sum(1)
    earlier=(scores==val[:,None])&(np.arange(q.shape[0])[None,:]<indices[:,None])
    return 1+greater+earlier.sum(1)

def scores_and_signals(x,z,bx,bz,idx,grid):
    raw=x[idx]@z.T;fixed=bx[idx]@bz.T
    p=raw.argmax(1);q=fixed.argmax(1);ar=np.arange(len(idx))
    raw_top=np.sort(raw,axis=1)[:,-2:]
    fixed_top=np.sort(fixed,axis=1)[:,-2:]
    rsep=separated_margin(raw,grid,p,2.)
    fsep=separated_margin(fixed,grid,q,2.)
    anchor=separated_margin(fixed,grid,p,2.)
    rr=reverse_rank(x,z,idx,p);fr=reverse_rank(bx,bz,idx,q)
    displacement=np.linalg.norm(grid[p]-grid[q],axis=1)
    ss={"max":raw_top[:,1],"margin":raw_top[:,1]-raw_top[:,0],"sep_margin":rsep,
        "reverse_rank":-rr.astype(float),"stability":-displacement,
        "anchor_robust":np.minimum(rsep,anchor),"fixed_anchor_margin":anchor,
        "fixed_margin_advantage":fsep-rsep,"fixed_reverse_advantage":np.log(rr)-np.log(fr),
        "fixed_top_margin_advantage":(fixed_top[:,1]-fixed_top[:,0])-(raw_top[:,1]-raw_top[:,0])}
    return p,q,ss

def evaluate(rows):
    cat=np.asarray([r["category"] for r in rows]);pairs=np.asarray([r["pair"] for r in rows])
    hit=np.asarray([r["raw"] for r in rows],bool);fixed=np.asarray([r["fixed"] for r in rows],bool)
    changed=np.asarray([r["changed"] for r in rows],bool)
    v={tag:np.array([r["signals"][tag] for r in rows]) for tag in rows[0]["signals"]}
    rank={tag:percentile_rank(vals) for tag,vals in v.items()}
    # Fixed equal rank weights, no optimization. Rank percentiles on this
    # diagnostic cohort only; not a deployable probability/threshold.
    conf={tag:v[tag] for tag in ("max","margin","sep_margin","reverse_rank","stability","anchor_robust","fixed_anchor_margin")}
    conf["one_map_combo"]=(rank["sep_margin"]+rank["reverse_rank"])/2
    conf["combo_plus_displacement"]=(rank["sep_margin"]+rank["reverse_rank"]+rank["stability"])/3
    conf["combo_plus_anchor"]=(rank["sep_margin"]+rank["reverse_rank"]+rank["fixed_anchor_margin"])/3
    conf["strong_one_map"]=(rank["max"]+rank["sep_margin"]+rank["reverse_rank"])/3
    conf["strong_plus_anchor"]=(rank["max"]+rank["sep_margin"]+rank["reverse_rank"]+rank["fixed_anchor_margin"])/4
    risk={tag:selective_risk(x,hit,cat) for tag,x in conf.items()}
    rng=np.random.default_rng(SEED)
    unique=np.unique(pairs); perm=rng.permutation(len(unique));pr={u:i for u,i in zip(unique,perm)}
    priority={"random_pair_order":np.array([pr[p] for p in pairs],float),
              "low_margin":-v["margin"],"low_sep_margin":-v["sep_margin"],
              "low_reverse_rank":-v["reverse_rank"],"large_displacement":-v["stability"],
              "low_one_map_combo":-conf["one_map_combo"],"low_combo_plus_anchor":-conf["combo_plus_anchor"],
              "fixed_margin_advantage":v["fixed_margin_advantage"],
              "fixed_reverse_advantage":v["fixed_reverse_advantage"],
              "advantage_combo":(rank["fixed_margin_advantage"]+rank["fixed_reverse_advantage"])/2}
    route={tag:routing_curve(p,hit,fixed,changed) for tag,p in priority.items()}
    switch=v["fixed_reverse_advantage"]>0
    routed=np.where(switch,fixed,hit)
    natural={"attempts":int(switch.sum()),"changed":int((switch&changed).sum()),"fixes":int((~hit&routed).sum()),"harms":int((hit&~routed).sum()),
             "accuracy":float(routed.mean()),"pair_mean":float(np.mean([routed[pairs==p].mean() for p in np.unique(pairs)]))}
    return {"natural_reverse_positive":natural,"n":len(hit),"raw_correct":int(hit.sum()),"fixed_correct":int(fixed.sum()),
            "fix":int((~hit&fixed).sum()),"harm":int((hit&~fixed).sum()),"both_wrong":int((~hit&~fixed).sum()),
            "predictions_changed":int(changed.sum()),"risk":risk,"route":route}

def main(args):
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    start=time.perf_counter()
    base_path=Path(args.baseline);base=json.loads(base_path.read_text())
    ids=validation_ids(args.spair,per_category=12,seed=20261224);assert ids==base["pair_ids"] and len(ids)==216
    assert base["rank"]==RANK and base["size"]==SIZE
    w=Path(args.weights);assert hashlib.sha256(w.read_bytes()).hexdigest()==base["weight_sha256"]
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return f[0].permute(1,2,0).float().cpu().numpy()
    blank=fit_blank_basis(encode(np.zeros((SIZE,SIZE,3),np.uint8)),RANK).vectors
    @lru_cache(maxsize=32)
    def cache(path):
        with Image.open(path) as im:
            im=im.convert("RGB");ss=im.size
            rgb=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
        x=unit_rows(encode(rgb).reshape(-1,C));u=unit_rows(x-(x@blank)@blank.T)
        return ss,x,u
    grid=grid_centers((G,G),(G,G));rows=[]
    for pair in ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        ss,x,bx=cache(str(paths[0].resolve()));ts,z,bz=cache(str(paths[1].resolve()))
        sc=grid_centers(ss,(G,G));tc=grid_centers(ts,(G,G));idx=nearest_grid_ids(q,sc)
        p,f,signals=scores_and_signals(x,z,bx,bz,idx,grid)
        # Ground truth used only here to label already-fixed predictions, never score candidates.
        raw=np.linalg.norm(tc[p]-t,axis=1)<=.1*scale
        fixed=np.linalg.norm(tc[f]-t,axis=1)<=.1*scale
        for i in range(len(idx)):
            rows.append({"category":cat,"pair":pair,"changed":bool(p[i]!=f[i]),"raw":bool(raw[i]),"fixed":bool(fixed[i]),
                         "signals":{k:float(a[i]) for k,a in signals.items()}})
    assert len(rows)==1566
    all_result=evaluate(rows)
    assert (all_result["raw_correct"],all_result["fixed_correct"],all_result["fix"],all_result["harm"])==(838,817,103,124)
    cats=sorted({r["category"] for r in rows})
    folds={"even":evaluate([r for r in rows if r["category"] in cats[::2]]),
           "odd":evaluate([r for r in rows if r["category"] in cats[1::2]])}
    result={"evidence":"fixed_prediction_reliability_and_routing_development_only",
            "baseline_sha256":hashlib.sha256(base_path.read_bytes()).hexdigest(),
            "all":all_result,"folds":folds,"fold_categories":{"even":cats[::2],"odd":cats[1::2]},
            "elapsed_s":time.perf_counter()-start}
    with out.open("x",encoding="utf-8") as f:json.dump({**result,"local_query_records":rows},f,indent=2)
    for name,r in (("all",all_result),*folds.items()):
        print(name,"counts",r["n"],r["raw_correct"],r["fixed_correct"],r["predictions_changed"])
        print("risk",[(k,round(v["aurc"],4),*[round(v["coverage"][t]["risk"],4) for t in ("0.5","0.75","0.9")]) for k,v in r["risk"].items()])
        print("route",[(k,*[v[t]["net"] for t in ("0.1","0.25","0.5","1.0")]) for k,v in r["route"].items()])
    print("runtime",result["elapsed_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","spair","dinov3-repo","weights","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
