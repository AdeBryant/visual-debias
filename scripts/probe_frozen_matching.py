"""Frozen rank-20 calibration bases: 108 non-calibration-category development pairs.
No independent holdout. All strengths fixed from nine calibration images only.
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
from scripts.probe_origin import SIZE,GRID,STRIDE,C,RANK,SEED,OFFSETS,shifted_rope,basis_from_moment
from scripts.probe_shift import translate
from scripts.probe_energy import gaussian_decode
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.subspace import trace_contrast_basis
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids

def deletion_sensitivity(rows,method,reference):
    """Leave-one-photo (both roles jointly) and leave-one-category descriptive ranges."""
    def calc(rr):
        n=sum(x["n"] for x in rr)
        differences=[x["arms"][method]["hit"]-x["arms"][reference]["hit"] for x in rr]
        return np.array([np.mean([a/x["n"] for a,x in zip(differences,rr)]),sum(differences)/n])
    full=calc(rows);out={}
    for tag,field in (("photo","photos"),("category","category")):
        members=sorted({v for r in rows for v in (r[field] if tag=="photo" else [r[field]])})
        values=[];counts=[]
        for v in members:
            kept=[r for r in rows if (v not in r[field] if tag=="photo" else v!=r[field])]
            counts.append(len(rows)-len(kept))
            if kept:values.append(calc(kept))
        a=np.stack(values)
        out[tag]={"groups":len(members),"max_incident_pairs":max(counts),
                  "range_pair":[float(a[:,0].min()),float(a[:,0].max())],
                  "range_micro":[float(a[:,1].min()),float(a[:,1].max())],
                  "sign_reversals_pair":int(np.sum(a[:,0]*full[0]<0)),
                  "sign_reversals_micro":int(np.sum(a[:,1]*full[1]<0))}
    return {"delta_pair":float(full[0]),"delta_micro":float(full[1]),**out}

def main(args):
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    start=time.perf_counter()
    baseline=Path(args.baseline);base=json.loads(baseline.read_text())
    prior_path=Path(args.prior);prior=json.loads(prior_path.read_text())
    assert prior["baseline_sha256"]==hashlib.sha256(baseline.read_bytes()).hexdigest()
    ids=validation_ids(args.spair,per_category=12,seed=20261224)
    assert ids==base["pair_ids"] and base["rank"]==RANK and base["size"]==SIZE
    chosen={}
    for pair in ids:
        cat=pair.rsplit(":",1)[1]
        if cat not in chosen:
            _,paths,*_=pair_annotation(args.spair,pair);chosen[cat]=paths[0]
    photos=sorted(chosen.items());cal=photos[::2];evaluation=photos[1::2]
    assert [c for c,_ in cal]==prior["splits"]["calibration"]
    assert [c for c,_ in evaluation]==prior["splits"]["evaluation"]
    use_ids=[p for p in ids if p.rsplit(":",1)[1] in prior["splits"]["evaluation"]]
    assert len(use_ids)==108
    weight=Path(args.weights);assert hashlib.sha256(weight.read_bytes()).hexdigest()==base["weight_sha256"]
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(str(weight),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb,off=None):
        hook=None
        if off is not None:
            hook=model.rope_embed.register_forward_hook(lambda m,i,o: shifted_rope(m,o,off))
        try:
            x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
            with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
            return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C))
        finally:
            if hook is not None:hook.remove()
    def read_rgb(path):
        with Image.open(path) as im:
            im=im.convert("RGB");return im.size,np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
    blank=fit_blank_basis(encode(np.zeros((SIZE,SIZE,3),np.uint8)),RANK).vectors
    random,_=np.linalg.qr(np.random.default_rng(SEED).standard_normal((C,RANK)))
    yi,xi=np.mgrid[0:GRID,0:GRID]
    qi=np.flatnonzero(((xi>=5)&(xi<GRID-5)&(yi>=5)&(yi<GRID-5)).ravel())
    moments={k:np.zeros((C,C)) for k in ("aligned","wrong","origin")}
    cal_native=[]
    for cat,path in cal:
        _,rgb=read_rgb(path);native=encode(rgb);cal_native.append(native)
        for off in OFFSETS:
            shifted=translate(rgb,off*STRIDE);j=qi+off;bad=j+off*GRID
            t=encode(shifted);o=encode(rgb,off)
            for tag,(a,b) in {"aligned":(native[qi],t[j]),"wrong":(native[qi],t[bad]),"origin":(native[qi],o[qi])}.items():
                d=a-b;moments[tag]+=d.T@d
    for tag,m in moments.items():assert np.isclose(np.trace(m),prior["moments_trace"][tag],rtol=1e-7)
    bases={"blank":blank,"random":random,**{tag:basis_from_moment(m) for tag,m in moments.items()}}
    # Equal deletion budget on native CALIBRATION photos, not evaluation features.
    contrast_eigenvalues=None
    if args.contrast:
        bases["contrast"],contrast_eigenvalues=trace_contrast_basis(moments["aligned"],moments["wrong"],RANK)
    energies={tag:float(np.mean([np.mean(np.sum((x@u)**2,axis=1)) for x in cal_native])) for tag,u in bases.items()}
    budget=min(v for k,v in energies.items() if k!="contrast");strength={tag:float(1-np.sqrt(max(0.,1-budget/e))) for tag,e in energies.items()}
    assert all(np.isclose(energies[k]*(2*v-v*v),min(budget,energies[k])) for k,v in strength.items())
    # The method names/configuration are frozen before any scoring.
    specs={**{tag+"_full":(tag,1.) for tag in bases},**{tag+"_matched":(tag,strength[tag]) for tag in bases}}
    eval_energies={}
    @lru_cache(maxsize=32)
    def cached(path):
        size,rgb=read_rgb(path);x=encode(rgb)
        p={tag:x@u for tag,u in bases.items()};e={tag:np.sum(v*v,axis=1) for tag,v in p.items()}
        eval_energies[Path(path).parent.name+"/"+Path(path).name]={tag:float(v.mean()) for tag,v in e.items()}
        return size,x,p,e
    rows=[];gate_count=0;gridxy=grid_centers((GRID,GRID),(GRID,GRID))
    for pair in use_ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        ss,s,sp,se=cached(str(paths[0].resolve()));ts,z,zp,ze=cached(str(paths[1].resolve()))
        sc=grid_centers(ss,(GRID,GRID));tc=grid_centers(ts,(GRID,GRID));idx=nearest_grid_ids(q,sc)
        raw=s[idx]@z.T;scores={"raw":raw}
        for tag,(name,v) in specs.items():
            alpha=2*v-v*v;denom=np.sqrt(1-alpha*se[name][idx,None])*np.sqrt(1-alpha*ze[name][None,:])
            assert np.min(denom)>1e-8
            scores[tag]=(raw-alpha*(sp[name][idx]@zp[name].T))/denom
        # Fixed query-input-only FoRIS-style approximation, not published keypoint runner.
        gate=(unit_rows(s[idx].mean(0,keepdims=True))@unit_rows(z.mean(0,keepdims=True)).T).item()<.8
        gate_count+=int(gate);scores["foris_style"]=scores["blank_full"] if gate else raw
        distances=np.linalg.norm(tc[None,:,:]-t[:,None,:],axis=-1);valid=distances<=.1*scale
        assert valid.any(1).all()
        row={"category":cat,"photos":[p.parent.name+"/"+p.name for p in paths],"n":len(idx),"arms":{}}
        for tag,score in scores.items():
            assert np.isfinite(score).all()
            order=np.argsort(-score,axis=1,kind="stable");pred=order[:,0]
            er=distances[np.arange(len(idx)),pred];hit=er<=.1*scale
            hit5=np.take_along_axis(valid,order[:,:5],axis=1).any(1)
            gp=gaussian_decode(score,tc,gridxy)
            soft=np.linalg.norm(gp-t,axis=1)<=.1*scale
            if tag=="raw":raw_hit=hit
            row["arms"][tag]={"hit":int(hit.sum()),"top5":int(hit5.sum()),"soft":int(soft.sum()),
                              "error":float(er.mean()),"fix":int((hit&~raw_hit).sum()),"harm":int((~hit&raw_hit).sum())}
        rows.append(row)
    def summary(rr):
        n=sum(r["n"] for r in rr)
        return {tag:{"pair_top1":float(np.mean([r["arms"][tag]["hit"]/r["n"] for r in rr])),
                      "micro_top1":sum(r["arms"][tag]["hit"] for r in rr)/n,
                      "pair_top5":float(np.mean([r["arms"][tag]["top5"]/r["n"] for r in rr])),
                      "gaussian_pair":float(np.mean([r["arms"][tag]["soft"]/r["n"] for r in rr])),
                      "gaussian_micro":sum(r["arms"][tag]["soft"] for r in rr)/n,
                      "mean_error":float(np.mean([r["arms"][tag]["error"] for r in rr])),
                      "fix":sum(r["arms"][tag]["fix"] for r in rr),"harm":sum(r["arms"][tag]["harm"] for r in rr)}
                for tag in rows[0]["arms"]}
    summary_all=summary(rows)
    for tag,r in summary_all.items():
        n=sum(row["n"] for row in rows)
        assert np.isclose((r["fix"]-r["harm"])/n,r["micro_top1"]-summary_all["raw"]["micro_top1"])
    sensitivity={tag:{ref:deletion_sensitivity(rows,tag,ref) for ref in ("raw","blank_full")}
                 for tag in ("aligned_full","origin_full","aligned_matched","origin_matched",*(("contrast_full","contrast_matched") if args.contrast else ()))}
    eval_energy={tag:float(np.mean([d[tag] for d in eval_energies.values()])) for tag in bases}
    result={"evidence":"frozen_basis_development_category_split_only","baseline_sha256":hashlib.sha256(baseline.read_bytes()).hexdigest(),
            "prior_sha256":hashlib.sha256(prior_path.read_bytes()).hexdigest(),"n_pairs":len(rows),
            "n_images":len(eval_energies),"n_queries":sum(r["n"] for r in rows),
            "splits":prior["splits"],"calibration_native_energy":energies,"matched_budget":budget,"matched_strength":strength,
            "eval_native_energy":eval_energy,"eval_matched_energy":{tag:e*(2*strength[tag]-strength[tag]**2) for tag,e in eval_energy.items()},
            "contrast_eigenvalues":None if contrast_eigenvalues is None else contrast_eigenvalues[:RANK].tolist(),"foris_style_gate_pairs":gate_count,"summary":summary_all,"sensitivity":sensitivity,"elapsed_s":time.perf_counter()-start}
    # Local aggregate-by-pair data retained for audit only; no images/features persisted.
    with output.open("x",encoding="utf-8") as f:json.dump({**result,"pair_records":rows},f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","prior","spair","dinov3-repo","weights","output"):p.add_argument("--"+flag,required=True)
    p.add_argument("--contrast",action="store_true",help="Add one predeclared trace-contrast candidate")
    main(p.parse_args())

