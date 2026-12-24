"""Approximate energy-matched controls, locked development pairs only.
Controls chosen using unlabeled energy statistics from the prior decomposition.
No use of independent holdout or official test.
"""
import argparse
from collections import defaultdict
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
    # Predeclare from the previous unlabeled aggregate, not retrieval scores.
    prior_path=Path(args.decomposition)
    prior=json.loads(prior_path.read_text())
    assert prior["baseline_sha256"]==hashlib.sha256(base_path.read_bytes()).hexdigest()
    eb,er=(prior["energy"][k]["mean"] for k in ("blank","random"))
    assert 0<er<eb<1
    partial=1-np.sqrt(1-er/eb)
    k=int(round(C*eb))
    # Nested QR retains the exact original random rank20 span.
    gaussian=rng.standard_normal((C,RANK))
    random,_=np.linalg.qr(np.hstack((gaussian,rng.standard_normal((C,k-RANK)))))
    old,_=np.linalg.qr(gaussian)
    assert np.allclose(random[:,:RANK]@random[:,:RANK].T,old@old.T,atol=1e-10)
    r20=random[:,:RANK]
    energy_by_image={}
    @lru_cache(maxsize=32)
    def cache(path):
        with Image.open(path) as img:
            im=img.convert("RGB");ss=im.size
            rgb=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
        x=unit_rows(encode(rgb).reshape(-1,C))
        p,r,n,e=split(x,blank)
        rp,rr,rn,re=split(x,r20)
        hp,hr,hn,he=split(x,random)
        # Partial attenuation is not an orthogonal projection.
        pe=e*(2*partial-partial**2)
        pp=x-partial*p@blank.T
        pn=np.linalg.norm(pp,axis=1)
        assert np.allclose(pn**2+pe,1,atol=1e-8)
        key=Path(path).parent.name+"/"+Path(path).name
        if key not in energy_by_image:
            energy_by_image[key]=(e.copy(),re.copy(),he.copy(),pe.copy())
        return ss,x,r/n[:,None],rr/rn[:,None],hr/hn[:,None],pp/pn[:,None]
    rows=defaultdict(list)
    gridxy=grid_centers((G,G),(G,G))
    for pair in ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        ss,s,b,r,h,p=cache(str(paths[0].resolve()))
        ts,z,bz,rz,hz,pz=cache(str(paths[1].resolve()))
        sc=grid_centers(ss,(G,G));tc=grid_centers(ts,(G,G));qi=nearest_grid_ids(q,sc)
        scores={tag:a[qi]@b.T for tag,a,b in (
            ("raw",s,z),("full",b,bz),("random20",r,rz),
            ("random_energy_matched",h,hz),("blank_partial_energy_matched",p,pz))}
        assert all(np.isfinite(v).all() for v in scores.values())
        distances=np.linalg.norm(tc[None,:,:]-t[:,None,:],axis=-1)
        valid=distances<=.1*scale
        assert valid.any(1).all()
        for tag,score in scores.items():
            order=np.argsort(-score,axis=1,kind="stable")
            pred=order[:,0];hit=valid[np.arange(len(qi)),pred];
            top5=np.take_along_axis(valid,order[:,:5],axis=1).any(1)
            gp=gaussian_decode(score,tc,gridxy);gerr=np.linalg.norm(gp-t,axis=1);ghit=gerr<=.1*scale
            rows[tag].append({"n":len(qi),"top1_count":int(hit.sum()),"top5_count":int(top5.sum()),
                              "top1_pair":float(hit.mean()),"top5_pair":float(top5.mean()),
                              "soft_count":int(ghit.sum()),"soft_pair":float(ghit.mean()),
                              "mean_error":float(distances[np.arange(len(qi)),pred].mean())})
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
    for i,tag in enumerate(("blank","random20","random_energy_matched","blank_partial_energy_matched")):
        vals=np.concatenate([v[i] for v in energy_by_image.values()])
        energies[tag]={"mean":float(vals.mean()),"quantiles":np.quantile(vals,[0,.25,.5,.75,1]).tolist()}
    result={"evidence":"energy_matched_development_only","n_pairs":len(ids),"n_images":len(energy_by_image),
            "baseline_sha256":hashlib.sha256(base_path.read_bytes()).hexdigest(),
            "prior_sha256":hashlib.sha256(prior_path.read_bytes()).hexdigest(),
            "protocol":"Full blank rank20, nested random rank20 and approximately energy-matched random rank K, partial blank with energy matched to random rank20; all normalized cosine, matched grid and Gaussian decoders. Match computed on previous unlabeled energy only.",
            "seed":SEED,"rank":RANK,"random_high_rank":k,"partial_attenuation":float(partial),
            "energy":energies,"summary":summary}
    assert abs(energies["blank_partial_energy_matched"]["mean"]-energies["random20"]["mean"])<1e-6
    assert np.isclose(summary["random20"]["pair_mean"],prior["summary"]["random_full"]["pair_mean"],atol=1e-9)
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","decomposition","spair","dinov3-repo","weights","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())

