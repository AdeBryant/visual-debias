"""Transfer fixed reliability signals to Oxford bark/graf real-view pairs."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib,json
from pathlib import Path
import sys,time,io,tarfile
import numpy as np
from PIL import Image
import torch
from scripts.probe_origin import SIZE,GRID,STRIDE,C,RANK,SEED,OFFSETS,shifted_rope,basis_from_moment
from scripts.probe_shift import translate
from scripts.probe_energy import gaussian_decode
from scripts.probe_reliability import scores_and_signals,evaluate
from visual_debias.geometry import transform_points,grid_oracle,summarize_geometry,resize_map
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.subspace import trace_contrast_basis
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids

def warp(rgb,H):
    # H maps integer source pixel centers to integer output pixel centers.
    # Inverse-map output centers with align_corners=False.
    y,x=np.mgrid[:SIZE,:SIZE]
    coord=transform_points(np.stack((x.ravel(),y.ravel()),1),np.linalg.inv(H))
    grid=torch.from_numpy((2*(coord+.5)/SIZE-1).reshape(1,SIZE,SIZE,2))
    img=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to(torch.float64)
    with torch.inference_mode():
        out=torch.nn.functional.grid_sample(img,grid,mode="bilinear",padding_mode="zeros",align_corners=False)
    return np.clip(np.rint(out[0].permute(1,2,0).numpy()),0,255).astype(np.uint8)

def centered(M):
    c=(SIZE-1)/2
    T=np.array([[1,0,c],[0,1,c],[0,0,1.]])
    return T@M@np.linalg.inv(T)

def transforms():
    r=np.deg2rad(15)
    return {
      "rotation15":centered(np.array([[np.cos(r),-np.sin(r),11],[np.sin(r),np.cos(r),-9],[0,0,1.]])),
      "affine":centered(np.array([[.83,.12,17],[-.08,1.07,-13],[0,0,1.]])),
      "perspective":centered(np.array([[.96,.09,19],[-.06,.94,-15],[.00038,-.00028,1.]]))}
def sanity():
    rgb=np.random.default_rng(SEED).integers(0,256,(SIZE,SIZE,3),dtype=np.uint8)
    assert np.array_equal(warp(rgb,np.eye(3)),rgb)
    H=np.array([[1.,0,32],[0,1,0],[0,0,1.]])
    assert np.array_equal(warp(rgb,H),translate(rgb,32))
    for H in transforms().values():
        pts=np.array([[64,96],[383.5,383.5],[697,300]])
        assert np.allclose(transform_points(transform_points(pts,H),np.linalg.inv(H)),pts,atol=1e-9)

def select_indices(rgb,truth):
    # Sample common interior with low/high local image texture quartiles.
    gray=np.asarray(rgb,float).mean(2)
    b=gray.reshape(GRID,STRIDE,GRID,STRIDE).transpose(0,2,1,3)
    grad=(np.abs(np.diff(b,axis=2)).mean((2,3))+np.abs(np.diff(b,axis=3)).mean((2,3))).ravel()
    yy,xx=np.divmod(np.arange(GRID*GRID),GRID)
    valid=np.flatnonzero((xx>=5)&(xx<GRID-5)&(yy>=5)&(yy<GRID-5)&(truth>=16).all(1)&(truth<=SIZE-17).all(1))
    order=valid[np.argsort(grad[valid],kind="stable")]
    k=len(order)//4
    if k<1:return {}
    n=min(k,64)
    rng=np.random.default_rng(SEED)
    return {"low":rng.choice(order[:k],n,replace=False),"high":rng.choice(order[-k:],n,replace=False)}

def main(args):
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    start=time.perf_counter();sanity()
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
    # No empirical calibration basis is required: only the same blank SVD as semantic run.
    centers=grid_centers((SIZE,SIZE),(GRID,GRID));grid=grid_centers((GRID,GRID),(GRID,GRID))
    archives={"bark":(Path(args.bark),5941281,"f631c09a0f43fc1e092203f32f8f27e2e43e59b524918255d45474c50c91ea4f"),
              "graf":(Path(args.graf),8414417,"999871b945ee968a00a0d5f9af957d1382fb9dae1511cdee9553366817b53b5b")}
    rows=[];counts={}
    for scene,(path,length,sha) in archives.items():
        assert path.stat().st_size==length and hashlib.sha256(path.read_bytes()).hexdigest()==sha
        with tarfile.open(path,"r:gz") as tar:
            members=tar.getmembers()
            expected={f"img{i}.ppm" for i in range(1,7)}|{f"H1to{i}p" for i in range(2,7)}
            assert len(members)==len(expected) and {m.name for m in members}==expected
            assert all(m.isfile() and 0<m.size<=2000000 for m in members)
            def read_im(i):
                with tar.extractfile(f"img{i}.ppm") as f:
                    with Image.open(io.BytesIO(f.read())) as im:
                        im=im.convert("RGB");return im.size,np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
            ss,rgb=read_im(1);x=encode(rgb);bx=unit_rows(x-(x@blank)@blank.T)
            for i in range(2,7):
                ts,zrgb=read_im(i);z=encode(zrgb);bz=unit_rows(z-(z@blank)@blank.T)
                with tar.extractfile(f"H1to{i}p") as f:H=np.loadtxt(io.BytesIO(f.read()))
                H_grid=resize_map(ts,(SIZE,SIZE))@H@np.linalg.inv(resize_map(ss,(SIZE,SIZE)))
                if scene=="graf" and i==3:
                    assert np.allclose(transform_points([[383.5,383.5]],H_grid),[[368.12558948,403.00096417]],atol=1e-6)
                truth=transform_points(centers,H_grid)
                strata=select_indices(rgb,truth);assert strata
                idx=np.concatenate(list(strata.values()))
                p,q,sig=scores_and_signals(x,z,bx,bz,idx,grid)
                raw=np.linalg.norm(centers[p]-truth[idx],axis=1)<=16+1e-9
                fixed=np.linalg.norm(centers[q]-truth[idx],axis=1)<=16+1e-9
                pair=f"{scene}/1-{i}";counts[pair]=(len(idx),int(raw.sum()),int(fixed.sum()))
                for j in range(len(idx)):
                    rows.append({"category":scene,"pair":pair,"changed":bool(p[j]!=q[j]),"raw":bool(raw[j]),"fixed":bool(fixed[j]),
                                 "signals":{k:float(a[j]) for k,a in sig.items()}})
    prior=json.loads(Path(args.real_prior).read_text())
    for k,(n,a,b) in counts.items():
        d=prior["cases"][k]
        assert d["n"]==n and round(d["arms"]["raw"]["16"]["hit"]*n)==a and round(d["arms"]["blank_full"]["16"]["hit"]*n)==b
    result={"evidence":"reliability_transfer_frozen_oxford_two_scenes","n":len(rows),"counts":counts,
            "real_prior_sha256":hashlib.sha256(Path(args.real_prior).read_bytes()).hexdigest(),
            "all":evaluate(rows),"scenes":{k:evaluate([r for r in rows if r["category"]==k]) for k in archives},
            "elapsed_s":time.perf_counter()-start}
    with output.open("x",encoding="utf-8") as f:json.dump({**result,"local_query_records":rows},f,indent=2)
    for name,r in (("all",result["all"]),*result["scenes"].items()):
        print(name,"counts",r["n"],r["raw_correct"],r["fixed_correct"],"natural",r["natural_reverse_positive"])
        print("risk",[(k,round(v["aurc"],4),*[round(v["coverage"][t]["risk"],4) for t in ("0.5","0.75","0.9")]) for k,v in r["risk"].items()])
        print("route",[(k,*[v[t]["net"] for t in ("0.1","0.25","0.5","1.0")]) for k,v in r["route"].items()])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","prior","spair","dinov3-repo","weights","bark","graf","real-prior","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
