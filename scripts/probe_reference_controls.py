"""Development-only stronger reference controls: Gaussian soft-argmax and
FoRIS-inspired two semantic alignment gates. Not official reproduction.
"""
import argparse
from collections import defaultdict, Counter
from functools import lru_cache
import hashlib,json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,remove_subspace,unit_rows
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids

SIZE=768
G=48; C=384
THRESHOLD=.80
SIGMA=7.
TEMP=.04

def decode(score,centers,grid_coordinates):
    """Return discrete argmax and Gaussian-localized soft expectation in pixel centers."""
    peak=np.argmax(score,axis=1)
    d2=((grid_coordinates[None,:,:]-grid_coordinates[peak,None,:])**2).sum(-1)
    weighted=score*np.exp(-d2/(2*SIGMA**2))
    probabilities=np.exp((weighted-weighted.max(1,keepdims=True))/TEMP)
    probabilities/=probabilities.sum(1,keepdims=True)
    return centers[peak],probabilities@centers

def main(args):
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    b=Path(args.baseline); base=json.loads(b.read_text())
    ids=validation_ids(args.spair,per_category=12,seed=20261224)
    assert base["pair_ids"]==ids and len(ids)==216 and base["size"]==SIZE and base["rank"]==20
    weights=Path(args.weights)
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==base["weight_sha256"]
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16
    torch.manual_seed(20261224);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(str(weights),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():
            f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        f=f[0].permute(1,2,0).float().cpu().numpy()
        assert f.shape==(G,G,C)
        return f
    basis=fit_blank_basis(encode(np.zeros((SIZE,SIZE,3),np.uint8)),20)
    @lru_cache(maxsize=64)
    def cache(path):
        with Image.open(path) as img:
            im=img.convert("RGB"); ss=im.size
            rgb=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
        f=encode(rgb)
        a,b=(remove_subspace(f,basis,x)[0].reshape(-1,C).astype(np.float32) for x in (0.,1.))
        return ss,unit_rows(a),unit_rows(b)
    metrics=defaultdict(list); gate_counts=Counter(); align_values=defaultdict(list)
    grid_coordinates=grid_centers((G,G),(G,G))
    for pair in ids:
        _,paths,q,t,scale=pair_annotation(args.spair,pair)
        ss,ra,fa=cache(str(paths[0].resolve()))
        ts,rb,fb=cache(str(paths[1].resolve()))
        sc=grid_centers(ss,(G,G));tc=grid_centers(ts,(G,G))
        qi=nearest_grid_ids(q,sc)
        raw=ra[qi]@rb.T; fixed=fa[qi]@fb.T
        # Two *adaptations* of mask-conditioned FoRIS semantic alignment
        # Eq.2-3 to keypoints: a per-query source descriptor or a prototype
        # averaging only supplied source keypoint descriptors. No target labels.
        target_mean=rb.mean(0); target_mean/=np.linalg.norm(target_mean)
        query_align=ra[qi]@target_mean
        source_proto=ra[qi].mean(0); source_proto/=np.linalg.norm(source_proto)
        pair_align=float(source_proto@target_mean)
        query_gate=query_align<THRESHOLD; pair_gate=pair_align<THRESHOLD
        score_maps={"raw":raw,"fixed":fixed,
            "semantic_gate_query":np.where(query_gate[:,None],fixed,raw),
            "semantic_gate_pair":fixed if pair_gate else raw}
        gate_counts["queries"]+=len(qi);gate_counts["pairs"]+=1
        gate_counts["query_debias"]+=int(query_gate.sum())
        gate_counts["pair_debias"]+=int(pair_gate)
        align_values["query"].extend(query_align.tolist());align_values["pair"].append(pair_align)
        for arm,score in score_maps.items():
            discrete,soft=decode(score,tc,grid_coordinates)
            for dec,pred in (("grid",discrete),("gauss_soft",soft)):
                err=np.linalg.norm(pred-t,axis=1)
                hit=err<=.1*scale
                metrics[(arm,dec)].append((len(hit),int(hit.sum()),float(hit.mean()),float(err.mean())))
    result={"evidence":"stronger_reference_controls_development_only","pairs":len(ids),
        "baseline_sha256":hashlib.sha256(b.read_bytes()).hexdigest(),
        "protocol":"same nearest source patch, original pixel-center coordinates, same normalized-black rank20, Gaussian sigma7 token units, temperature0.04; not exact official INSID3 evaluator; FoRIS keypoint adaptation no target labels",
        "gate_threshold":THRESHOLD,"gate_counts":dict(gate_counts),
        "alignment_quantiles":{k:np.quantile(v,[0.,.25,.5,.75,1.]).tolist() for k,v in align_values.items()},
        "summary":{}}
    for (arm,dec),rows in metrics.items():
        n=sum(r[0] for r in rows)
        result["summary"].setdefault(arm,{})[dec]={
            "n_queries":n,"query_micro":float(sum(r[1] for r in rows)/n),
            "pair_mean":float(np.mean([r[2] for r in rows])),
            "pair_mean_error_px":float(np.mean([r[3] for r in rows]))}
    for arm,tag in (("raw","raw"),("fixed","blank_svd")):
        assert np.isclose(result["summary"][arm]["grid"]["pair_mean"],base["summary"][tag]["top1"],atol=1e-9)
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","spair","dinov3-repo","weights","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
