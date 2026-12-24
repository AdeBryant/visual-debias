"""Controlled translation audit, development images only.

No new correction or fitting. Subpatch offsets expose grid quantization;
low/high image texture is an unsupervised stratification, not semantics.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from visual_debias.projection import fit_blank_basis, remove_subspace, unit_rows
from visual_debias.spair import validation_ids, pair_annotation, grid_centers

SIZE=768
PATCH=16
GRID=SIZE//PATCH
WIDTH=384
SHIFTS=(64,65,68,72,80)
SEED=20261225
POINTS_PER_STRATUM=32
TOLERANCE=PATCH/2


def translate(image, dx):
    """Integer-pixel horizontal displacement into zero-padded same-size canvas."""
    if not 0<abs(dx)<image.shape[1]:
        raise ValueError("Invalid displacement")
    shifted=np.zeros_like(image)
    n=abs(dx)
    if dx>0:
        shifted[:,n:]=image[:,:-n]
    else:
        shifted[:,:-n]=image[:,n:]
    return shifted


def candidates(dx):
    x=np.arange(GRID)*PATCH
    inside=(x>=max(dx,0))&(x+PATCH<=SIZE+min(dx,0))
    return np.flatnonzero(np.tile(inside,GRID))


def texture_strata(rgb, seed):
    gray=np.asarray(rgb,dtype=np.float32).mean(axis=2)
    blocks=gray.reshape(GRID,PATCH,GRID,PATCH).transpose(0,2,1,3)
    e=(np.abs(np.diff(blocks,axis=2)).mean(axis=(2,3))+
       np.abs(np.diff(blocks,axis=3)).mean(axis=(2,3))).ravel()
    ys,xs=np.divmod(np.arange(GRID*GRID),GRID)
    margin=int(np.ceil(max(SHIFTS)/PATCH))+1
    valid=np.flatnonzero((xs>=margin)&(xs<GRID-margin)&(ys>=2)&(ys<GRID-2))
    ordered=valid[np.argsort(e[valid],kind="stable")]
    k=len(ordered)//4
    rng=np.random.default_rng(seed)
    low=rng.choice(ordered[:k],POINTS_PER_STRATUM,replace=False)
    high=rng.choice(ordered[-k:],POINTS_PER_STRATUM,replace=False)
    assert not set(low).intersection(high)
    return {"low":low,"high":high}, e


def evaluate(source,target,qi,cand,centers,dx):
    true=centers[qi]+np.asarray([dx,0])
    dist=np.linalg.norm(centers[cand][None,:,:]-true[:,None,:],axis=2)
    oracle=dist.min(axis=1)
    # Both nearest cells are valid at a half-stride offset; never call
    # same-coordinate a false match when it can be a true target.
    score=unit_rows(source[qi])@unit_rows(target[cand]).T
    order=np.argsort(-score,axis=1,kind="stable")
    top=order[:,0]
    errors=dist[np.arange(len(qi)),top]
    same=cand[top]==qi
    good=errors<=TOLERANCE+1e-9
    top5=(np.take_along_axis(dist,order[:,:5],axis=1)<=TOLERANCE+1e-9).any(1)
    nearest_true=(dist<=oracle[:,None]+1e-9)
    true_best=np.max(np.where(nearest_true,score,-np.inf),axis=1)
    same_ix=np.searchsorted(cand,qi)
    assert np.array_equal(cand[same_ix],qi)
    same_score=score[np.arange(len(qi)),same_ix]
    assert (oracle<=TOLERANCE+1e-9).all()
    return {
        "hit":good,"top5":top5,"error":errors,"oracle":oracle,
        "same_wrong":same&~good,"true_similarity":true_best,
        "same_similarity":same_score,"true_minus_same":true_best-same_score}


def summarize(records):
    n=sum(len(r["hit"]) for r in records)
    return {
        "n_queries":n,
        "top1_hit":float(sum(r["hit"].sum() for r in records)/n),
        "top5_hit":float(sum(r["top5"].sum() for r in records)/n),
        "mean_error_px":float(sum(r["error"].sum() for r in records)/n),
        "mean_grid_oracle_px":float(sum(r["oracle"].sum() for r in records)/n),
        "same_coordinate_wrong":int(sum(r["same_wrong"].sum() for r in records)),
        "mean_true_similarity":float(sum(r["true_similarity"].sum() for r in records)/n),
        "mean_same_similarity":float(sum(r["same_similarity"].sum() for r in records)/n),
        "mean_true_minus_same":float(sum(r["true_minus_same"].sum() for r in records)/n),
    }


def run(args):
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    base_path=Path(args.baseline)
    base=json.loads(base_path.read_text())
    assert base["evidence"]=="spair_val" and base["size"]==SIZE and base["rank"]==20
    ids=validation_ids(args.spair,per_category=12,seed=20261224)
    assert ids==base["pair_ids"]
    # Select first source photo from every category in the already-used
    # development cohort. No access to held-out labels or images.
    chosen={}
    for pair in ids:
        cat=pair.rsplit(":",1)[1]
        if cat not in chosen:
            _,paths,*_=pair_annotation(args.spair,pair)
            chosen[cat]=paths[0]
    assert len(chosen)==18
    weight=Path(args.weights)
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==base["weight_sha256"]
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16
    torch.manual_seed(SEED); torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(str(weight),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():
            feat=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        feat=feat[0].permute(1,2,0).float().cpu().numpy()
        assert feat.shape==(GRID,GRID,WIDTH) and np.isfinite(feat).all()
        return feat
    basis=fit_blank_basis(encode(np.zeros((SIZE,SIZE,3),np.uint8)),20)
    def arms(rgb):
        f=encode(rgb)
        return {k:remove_subspace(f,basis,v)[0].reshape(-1,WIDTH).astype(np.float32)
                for k,v in (("raw",0.),("fixed",1.))}
    centers=grid_centers((SIZE,SIZE),(GRID,GRID))
    records=defaultdict(list); paired=defaultdict(lambda:{"fix":0,"harm":0})
    texture_values=defaultdict(list); per_image_texture=[]
    orig_arms=[]; orig_indices=[]
    for im_idx,(cat,path) in enumerate(sorted(chosen.items())):
        with Image.open(path) as im:
            rgb=np.asarray(im.convert("RGB").resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
        strata,e=texture_strata(rgb,SEED+im_idx)
        for tag,qi in strata.items(): texture_values[tag].extend(e[qi].tolist())
        orig=arms(rgb); orig_arms.append(orig); orig_indices.append(strata)
        for abs_dx in SHIFTS:
            for dx in (-abs_dx,abs_dx):
                target_rgb=translate(rgb,dx)
                target=arms(target_rgb); cand=candidates(dx)
                for tag,qi in strata.items():
                    if dx%PATCH==0:
                        for idx in qi:
                            y,x=divmod(int(idx),GRID)
                            xx=x+dx//PATCH
                            assert np.array_equal(rgb[y*PATCH:(y+1)*PATCH,x*PATCH:(x+1)*PATCH],
                                                  target_rgb[y*PATCH:(y+1)*PATCH,xx*PATCH:(xx+1)*PATCH])
                    pair={}
                    for arm in ("raw","fixed"):
                        out=evaluate(orig[arm],target[arm],qi,cand,centers,dx)
                        records[(tag,abs_dx,arm)].append(out)
                        pair[arm]=out
                    paired[(tag,abs_dx)]["fix"]+=int((~pair["raw"]["hit"]&pair["fixed"]["hit"]).sum())
                    paired[(tag,abs_dx)]["harm"]+=int((pair["raw"]["hit"]&~pair["fixed"]["hit"]).sum())
    # Cross-photo *descriptive* same-coordinate similarity preference, not
    # labeled correspondence outcomes. Cyclic pairing of distinct categories;
    # matching at a coordinate is not certified wrong by category alone.
    cross=defaultdict(list)
    for i,(src,qs) in enumerate(zip(orig_arms,orig_indices)):
        tgt=orig_arms[(i+1)%len(orig_arms)]
        for tag,idx in qs.items():
            row,col=np.divmod(idx,GRID)
            neighbors=np.stack([idx-4,idx+4,idx-4*GRID,idx+4*GRID],axis=1)
            # selected y margin is 2, exclude where vertical offsets reach outside.
            mask=(row>=4)&(row<GRID-4)
            idx=idx[mask]; neighbors=neighbors[mask]
            for arm in ("raw","fixed"):
                q=unit_rows(src[arm][idx]); z=unit_rows(tgt[arm])
                same=(q*z[idx]).sum(1)
                other=(q[:,None,:]*z[neighbors]).sum(2).mean(1)
                cross[(tag,arm)].extend((same-other).tolist())
    result={"evidence":"controlled_translation_development_probe",
      "baseline_sha256":hashlib.sha256(base_path.read_bytes()).hexdigest(),
      "n_images":len(chosen),"size":SIZE,"stride":PATCH,"rank":20,"seed":SEED,
      "offsets_px":list(SHIFTS),"signs":[-1,1],"tolerance_px":TOLERANCE,
      "selection":"32 random patch centers from lowest and highest within-image gradient quartiles; common interior; first source photo per development category; never evaluative heldout",
      "texture_gradient_mean":{tag:float(np.mean(vals)) for tag,vals in texture_values.items()},
      "strata":{tag:{str(dx):{arm:summarize(records[(tag,dx,arm)]) for arm in ("raw","fixed")}
                              for dx in SHIFTS} for tag in ("low","high")},
      "paired":{tag:{str(dx):paired[(tag,dx)] for dx in SHIFTS} for tag in ("low","high")},
      "cross_photo_excess":{tag:{arm:{"n":len(cross[(tag,arm)]),"mean":float(np.mean(cross[(tag,arm)]))}
                                            for arm in ("raw","fixed")} for tag in ("low","high")}}
    with output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","spair","dinov3-repo","weights","output"):p.add_argument("--"+flag,required=True)
    run(p.parse_args())
