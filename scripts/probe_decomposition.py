"""Factor the fixed projection score into removal and norm effects.
Development only, no trained model and no target labels used for selection.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib,json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids
SIZE=768;G=48;C=384;RANK=20;SEED=20261225

def split(x,u):
    parallel=x@u
    residual=x-parallel@u.T
    norm=np.linalg.norm(residual,axis=1)
    energy=np.sum(parallel**2,axis=1)
    assert norm.min()>1e-8 and np.allclose(norm**2+energy,1.,atol=1e-8)
    return parallel,residual,norm,energy

def rank_scores(q,t,qr,tr,qp,tp,qn,tn):
    raw=q@t.T
    removed=qr@tr.T
    deleted=qp@tp.T
    denom=qn[:,None]*tn[None,:]
    assert np.allclose(raw,removed+deleted,atol=1e-8)
    return raw,removed,deleted,denom

def gaussian_decode(score,centers,gridxy):
    peak=score.argmax(1)
    delta=((gridxy[None,:,:]-gridxy[peak,None,:])**2).sum(2)
    logits=score*np.exp(-delta/(2*7.**2))
    weights=np.exp((logits-logits.max(1,keepdims=True))/.04)
    weights/=weights.sum(1,keepdims=True)
    return weights@centers

def main(args):
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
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
    def encode(img):
        x=torch.from_numpy(img.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return f[0].permute(1,2,0).float().cpu().numpy()
    blank=fit_blank_basis(encode(np.zeros((SIZE,SIZE,3),np.uint8)),RANK).vectors
    rng=np.random.default_rng(SEED)
    random,_=np.linalg.qr(rng.standard_normal((C,RANK)))
    energy_by_image={}
    @lru_cache(maxsize=32)
    def cache(path):
        with Image.open(path) as img:
            im=img.convert("RGB");ss=im.size
            rgb=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
        x=unit_rows(encode(rgb).reshape(-1,C))
        p,r,n,e=split(x,blank);rp,rr,rn,re=split(x,random)
        key=Path(path).parent.name+"/"+Path(path).name
        # same deterministic within-target image permutation whenever reused.
        perm_seed=int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:16],16)
        permutation=np.random.default_rng(perm_seed).permutation(len(n))
        if key not in energy_by_image:
            energy_by_image[key]=(e.copy(),re.copy())
        return ss,x,p,r,n,rp,rr,rn,permutation
    rows=defaultdict(list); margins=defaultdict(list); flips=defaultdict(Counter)
    gridxy=grid_centers((G,G),(G,G))
    for pair in ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        ss,s,sp,sr,sn,scp,scr,scn,_=cache(str(paths[0].resolve()))
        ts,z,zp,zr,zn,zcp,zcr,zcn,perm=cache(str(paths[1].resolve()))
        sc=grid_centers(ss,(G,G));tc=grid_centers(ts,(G,G));qi=nearest_grid_ids(q,sc)
        raw,removed,deleted,denom=rank_scores(s[qi],z,sr[qi],zr,sp[qi],zp,sn[qi],zn)
        _,rand_removed,_,rand_denom=rank_scores(s[qi],z,scr[qi],zcr,scp[qi],zcp,scn[qi],zcn)
        perm_denom=sn[qi,None]*zn[perm][None,:]
        scores={"raw":raw,"remove_only":removed,"reweight_only":raw/denom,"full":removed/denom,
                "random_remove_only":rand_removed,"random_full":rand_removed/rand_denom,
                "shuffle_full_norm":removed/perm_denom,"shuffle_raw_norm":raw/perm_denom}
        assert all(np.isfinite(v).all() for v in scores.values())
        distances=np.linalg.norm(tc[None,:,:]-t[:,None,:],axis=-1)
        valid=distances<=.1*scale
        assert valid.any(1).all()
        preds={};hits={}
        for tag,score in scores.items():
            order=np.argsort(-score,axis=1,kind="stable")
            pred=order[:,0];hit=valid[np.arange(len(qi)),pred];preds[tag]=pred;hits[tag]=hit
            top5=np.take_along_axis(valid,order[:,:5],axis=1).any(1)
            gp=gaussian_decode(score,tc,gridxy);gerr=np.linalg.norm(gp-t,axis=1);ghit=gerr<=.1*scale
            rows[tag].append({"n":len(qi),"top1_count":int(hit.sum()),"top5_count":int(top5.sum()),
                              "top1_pair":float(hit.mean()),"top5_pair":float(top5.mean()),
                              "soft_count":int(ghit.sum()),"soft_pair":float(ghit.mean()),
                              "mean_error":float(distances[np.arange(len(qi)),pred].mean())})
        for i,(a,b) in enumerate(zip(hits["raw"],hits["full"])):
            if a==b:continue
            label="harm" if a else "fix"
            good=preds["raw"][i] if a else preds["full"][i]
            bad=preds["full"][i] if a else preds["raw"][i]
            assert valid[i,good] and not valid[i,bad]
            # Same good and bad tokens for every score, fixed even if argmax changes.
            margin={k:float(v[i,good]-v[i,bad]) for k,v in scores.items()}
            margin["deleted"]=float(deleted[i,good]-deleted[i,bad])
            margin["target_good_removed_energy"]=float(1-zn[good]**2)
            margin["target_bad_removed_energy"]=float(1-zn[bad]**2)
            margins[label].append(margin)
            for tag in ("remove_only","reweight_only","random_full","shuffle_full_norm","shuffle_raw_norm"):
                flips[label][tag+"_prefers_correct"]+=int(margin[tag]>0)
                flips[label][tag+"_top1_correct"]+=int(hits[tag][i])
    summary={}
    for a,v in rows.items():
        n=sum(r["n"] for r in v)
        summary[a]={"n":n,"query_micro":sum(r["top1_count"] for r in v)/n,
          "pair_mean":float(np.mean([r["top1_pair"] for r in v])),
          "top5_micro":sum(r["top5_count"] for r in v)/n,
          "top5_pair_mean":float(np.mean([r["top5_pair"] for r in v])),
          "soft_micro":sum(r["soft_count"] for r in v)/n,
          "soft_pair_mean":float(np.mean([r["soft_pair"] for r in v])),
          "mean_pixel_error":float(np.mean([r["mean_error"] for r in v]))}
    for a,b in (("raw","raw"),("full","blank_svd")):
        assert np.isclose(summary[a]["pair_mean"],base["summary"][b]["top1"],atol=1e-9)
    energies={}
    for i,tag in enumerate(("blank","random")):
        vals=np.concatenate([v[i] for v in energy_by_image.values()])
        energies[tag]={"mean":float(vals.mean()),"quantiles":np.quantile(vals,[0,.25,.5,.75,1]).tolist()}
    result={"evidence":"projection_decomposition_development_only","n_pairs":len(ids),"n_images":len(energy_by_image),
            "baseline_sha256":hashlib.sha256(base_path.read_bytes()).hexdigest(),
            "protocol":"raw, removal only, raw divided by true residual norm product, full; seeded random orthogonal rank20 and target-norm shuffled controls; non-cosine arms are diagnostics; query residual factor retained for Gaussian decode; fixed true/decoy tokens on flips",
            "seed":SEED,"rank":RANK,"energy":energies,"summary":summary,
            "flip_counts":{k:len(v) for k,v in margins.items()},
            "flip_margins_mean":{k:{f:float(np.mean([j[f] for j in v])) for f in v[0]} for k,v in margins.items()},
            "flip_decisions":dict(flips)}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","spair","dinov3-repo","weights","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
