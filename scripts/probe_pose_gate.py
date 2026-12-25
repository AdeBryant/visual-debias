"""Frozen unlabeled pose proxy for raw-vs-blank routing on DEV only."""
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
from visual_debias.geometry import transform_points,grid_oracle,summarize_geometry,resize_map
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.subspace import trace_contrast_basis
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids,portable_annotation_name
from visual_debias.geo_ambiguity import group_siblings,geometry_example
from visual_debias.pose_gate import mutual_stats,pose_switches
from visual_debias.reliability import percentile_rank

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
    # Confirm the calibration strengths exactly match prior frozen gate record.
    gatepath=Path(args.frozen);frozen=json.loads(gatepath.read_text())
    assert frozen["prior_sha256"]==hashlib.sha256(prior_path.read_bytes()).hexdigest()
    assert all(np.isclose(strength[k],frozen["matched_strength"][k],atol=1e-12) for k in strength)
    if not args.contrast:raise ValueError("Use the frozen contrast gate")
    centers=grid_centers((SIZE,SIZE),(GRID,GRID));gridxy=grid_centers((GRID,GRID),(GRID,GRID))
    # Original dev pair records only. Open exact matching per-image labels
    # from the authorized archive; never open annotation/image outside DEV.
    groups=json.loads(Path(args.groups).read_text())["groups"]
    assert set(groups)=={p.rsplit(":",1)[1] for p in ids}
    for cat,g in groups.items():
        flat=[j for v in g for j in v];assert len(flat)==len(set(flat)) and all(0<=j<30 for j in flat)
    p_root=Path(args.spair)
    ann={p:json.loads((p_root/"PairAnnotation/val"/portable_annotation_name(p)).read_text()) for p in ids}
    def name(a,role):
        return "SPair-71k/ImageAnnotation/"+a["category"]+"/"+a[role+"_imname"].replace(".jpg",".json")
    expected={name(a,role) for a in ann.values() for role in ("src","trg")}
    assert len(expected)==250
    archive=Path(args.archive);assert archive.stat().st_size==226961117
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=="d145eebe4d7d02ff0b9e2746dd3d72cfcb872df0dcfd6f3227576eb594408809"
    with tarfile.open(archive,"r:gz") as tar:
        members=[m for m in tar.getmembers() if m.name in expected]
        assert len(members)==len(expected) and {m.name for m in members}==expected and all(m.isfile() and m.size<=10000 for m in members)
        image_ann={m.name:json.load(tar.extractfile(m)) for m in members}
    energies0=json.loads(Path(args.energy).read_text())
    k=energies0["random_high_rank"];part=energies0["partial_attenuation"]
    rng=np.random.default_rng(SEED);r,_=np.linalg.qr(np.hstack((rng.standard_normal((C,RANK)),rng.standard_normal((C,k-RANK)))))
    assert np.allclose(r[:,:RANK]@r[:,:RANK].T,random@random.T,atol=1e-10)
    arms={"blank_full":(blank,1.),"blank_partial":(blank,part),"random20":(r[:,:RANK],1.),"random69":(r,1.),
          "contrast_full":(bases["contrast"],1.),"contrast_matched":(bases["contrast"],strength["contrast"])}
    @lru_cache(maxsize=32)
    def cache(path):
        size,rgb=read_rgb(path);return size,encode(rgb)
    @lru_cache(maxsize=32)
    def flip_cache(path,axis):
        _,rgb=read_rgb(path)
        return encode(np.flip(rgb,axis=axis).copy())
    rows=[];pair_records={}
    for pair in ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        a=ann[pair];src=image_ann[name(a,"src")];dst=image_ann[name(a,"trg")]
        kid=list(map(int,a["kps_ids"]));assert len(kid)==len(q)==len(t) and a["mirror"]==0
        for i,j in enumerate(kid):
            assert src["kps"][str(j)]==a["src_kps"][i] and dst["kps"][str(j)]==a["trg_kps"][i]
        az1=src["azimuth_id"];az2=dst["azimuth_id"];assert 0<=az1<8 and 0<=az2<8
        pose=min(abs(az1-az2),8-abs(az1-az2))
        ss,x=cache(str(paths[0]));ts,z=cache(str(paths[1]))
        # Compute pair gate without coordinates, pose/group labels or boxes.
        native=mutual_stats(x,z,gridxy);hf=mutual_stats(flip_cache(str(paths[0]),1),z,gridxy);vf=mutual_stats(flip_cache(str(paths[0]),0),z,gridxy)
        switches=pose_switches(native,hf,vf)
        pair_records[pair]={**switches,"native":native,"horizontal_flip":hf,"vertical_flip":vf,"pose_gap_eval_only":pose,"category":cat,"src":str(paths[0]),"dst":str(paths[1])}
        sc=grid_centers(ss,(GRID,GRID));tc=grid_centers(ts,(GRID,GRID));idx=nearest_grid_ids(q,sc)
        raw=x[idx]@z.T
        maps={"raw":raw}
        # Same coordinate identity in the mirrored image; no semantic keypoint permutation.
        reflected=q.copy();reflected[:,0]=ss[0]-1-reflected[:,0]
        hf_idx=nearest_grid_ids(reflected,sc)
        reflected=q.copy();reflected[:,1]=ss[1]-1-reflected[:,1]
        vf_idx=nearest_grid_ids(reflected,sc)
        maps["horizontal_direct"]=flip_cache(str(paths[0]),1)[hf_idx]@z.T
        maps["vertical_direct"]=flip_cache(str(paths[0]),0)[vf_idx]@z.T
        for tag,(u,s) in arms.items():
            if tag.startswith("contrast") and cat not in prior["splits"]["evaluation"]:continue
            xx=x[idx]@u;zz=z@u;alpha=2*s-s*s
            maps[tag]=(raw-alpha*xx@zz.T)/np.sqrt((1-alpha*(xx*xx).sum(1))[:,None]*(1-alpha*(zz*zz).sum(1))[None,:])
        for i,j in enumerate(kid):
            sib=group_siblings(j,dst["kps"],groups[cat])
            siblings=[dst["kps"][str(l)] for l in sib]
            rows.append({"pair":pair,"category":cat,"pose_gap":pose,"geo":bool(sib),
                         "eval_group":cat in prior["splits"]["evaluation"],
                         "arms":{k:geometry_example(v[i],tc,t[i],siblings,.1*scale) for k,v in maps.items()}})
    assert len(rows)==1566
    assert sum(r["arms"]["raw"]["hit"] for r in rows)==838
    assert sum(r["arms"]["blank_full"]["hit"] for r in rows)==817
    # Frozen orientation controls and random pair gate matched per category.
    # A pose-conditioned label gate is descriptive only, not deployable.
    random_gate={}
    for cat in sorted({r["category"] for r in rows}):
        ps=[p for p,v in pair_records.items() if v["category"]==cat]
        n=sum(pair_records[p]["horizontal"] for p in ps)
        chosen=sorted(ps,key=lambda p:hashlib.sha256(f"20261225:{p}".encode()).hexdigest())[:n]
        random_gate.update({p:p in chosen for p in ps})
    for r in rows:
        a=r["arms"];p=r["pair"];g=pair_records[p]
        for tag in ("horizontal","vertical","horizontal_specific","negative_corr"):
            a[tag+"_blank_gate"]=a["blank_full"] if g[tag] else a["raw"]
        for which in ("horizontal","vertical","horizontal_specific"):
            alt="vertical_direct" if which=="vertical" else "horizontal_direct"
            a[which+"_direct_gate"]=a[alt] if g[which] else a["raw"]
        for arm in ("blank_partial","random20","random69"):
            a["horizontal_"+arm+"_gate"]=a[arm] if g["horizontal"] else a["raw"]
        a["random_pair_blank_gate"]=a["blank_full"] if random_gate[p] else a["raw"]
        a["gt_pose_descriptive_only"]=a["blank_full"] if r["pose_gap"]>=3 else a["raw"]
    # All aggregation is evaluation only, no threshold tuning.
    def aggregate(subset,tag):
        rs=[r for r in subset if tag in r["arms"]]
        if not rs:return {"n":0}
        vs=[r["arms"][tag] for r in rs];h=np.array([a["hit"] for a in vs]);rh=np.array([r["arms"]["raw"]["hit"] for r in rs])
        pairs=np.array([r["pair"] for r in rs])
        group=[a["oracle_group"] for a in vs if a["oracle_group"] is not None]
        return {"n":len(rs),"pairs":len(np.unique(pairs)),"correct":int(h.sum()),"micro":float(h.mean()),
                "pair_macro":float(np.mean([h[pairs==p].mean() for p in np.unique(pairs)])),
                "sibling_only":int(sum(a["sibling_only"] for a in vs)),"fix":int((~rh&h).sum()),"harm":int((rh&~h).sum()),
                "oracle_n":len(group),"oracle_correct":int(sum(group))}
    subsets={"all":rows,"geo":[r for r in rows if r["geo"]],"non_geo":[r for r in rows if not r["geo"]],
             "geo_separated":[r for r in rows if r["geo"] and r["arms"]["raw"]["separated"]],
             "eval_all":[r for r in rows if r["eval_group"]],
             "eval_geo":[r for r in rows if r["eval_group"] and r["geo"]],
             "eval_non_geo":[r for r in rows if r["eval_group"] and not r["geo"]],
             "eval_geo_separated":[r for r in rows if r["eval_group"] and r["geo"] and r["arms"]["raw"]["separated"]]}
    for gap in range(5):
        subsets[f"geo_pose{gap}"]=[r for r in rows if r["geo"] and r["pose_gap"]==gap]
        subsets[f"non_geo_pose{gap}"]=[r for r in rows if not r["geo"] and r["pose_gap"]==gap]
    tags=("raw",*arms.keys(),"horizontal_blank_gate","vertical_blank_gate","horizontal_specific_blank_gate","negative_corr_blank_gate","horizontal_blank_partial_gate","horizontal_random20_gate","horizontal_random69_gate","random_pair_blank_gate","gt_pose_descriptive_only","horizontal_direct","vertical_direct","horizontal_direct_gate","vertical_direct_gate","horizontal_specific_direct_gate")
    # Sensitivity: remove a category or all rows involving one photo in either role.
    h=np.array([r["arms"]["raw"]["hit"] for r in rows],bool)
    cats=np.array([r["category"] for r in rows]);ps=np.array([r["pair"] for r in rows]);ph1=np.array([pair_records[p]["src"] for p in ps]);ph2=np.array([pair_records[p]["dst"] for p in ps])
    sens={}
    for tag in tags[7:]:
        a=np.array([r["arms"][tag]["hit"] for r in rows],bool);delta=a.astype(float)-h
        catdel=[float(delta[cats!=c].mean()) for c in np.unique(cats)]
        photodel=[float(delta[(ph1!=p)&(ph2!=p)].mean()) for p in np.unique(np.r_[ph1,ph2])]
        sens[tag]={"category_delete_range":[min(catdel),max(catdel)],"photo_delete_range":[min(photodel),max(photodel)],"net":int(delta.sum())}
    gate_metrics={}
    reciprocal_support={}
    for k in ("horizontal","vertical","horizontal_specific"):
        vals=[v for v in pair_records.values() if v[k]]
        reciprocal_support[k]={"n":len(vals),**{a:float(np.mean([v[a]["count"] for v in vals])) for a in ("native","horizontal_flip","vertical_flip")}}
    pvals=list(pair_records.values());high=np.array([v["pose_gap_eval_only"]>=3 for v in pvals],bool)
    for k in ("horizontal","vertical","horizontal_specific","negative_corr"):
        switch=np.array([v[k] for v in pvals],bool)
        gate_metrics[k]={"selected":int(switch.sum()),"high_selected":int((switch&high).sum()),"low_selected":int((switch&~high).sum()),"high_total":int(high.sum()),"low_total":int((~high).sum())}
    for k in ("h_gain","v_gain"):
        vals=np.array([v[k] for v in pvals]);compare=vals[high,None]-vals[~high][None,:]
        gate_metrics[k]={"auc_high_pose":float(((compare>0)+.5*(compare==0)).mean())}
    result={"evidence":"frozen_unlabeled_pose_gate_development_only","archive_sha256":"d145eebe4d7d02ff0b9e2746dd3d72cfcb872df0dcfd6f3227576eb594408809",
            "group_sha256":hashlib.sha256(Path(args.groups).read_bytes()).hexdigest(),
            "summary":{k:{tag:aggregate(v,tag) for tag in tags if not tag.startswith("contrast") or k.startswith("eval_")} for k,v in subsets.items()},
            "gate_metrics":gate_metrics,"reciprocal_support":reciprocal_support,"sensitivity":sens,"elapsed_s":time.perf_counter()-start}
    with output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    for k,v in result["summary"].items():print(k,[(tag,a["n"],a.get("correct"),a.get("pair_macro"),a.get("sibling_only"),a.get("oracle_n"),a.get("oracle_correct")) for tag,a in v.items()])
    print("gate_metrics",gate_metrics);print("sensitivity",sens);print("seconds",result["elapsed_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","prior","frozen","spair","dinov3-repo","weights","archive","groups","energy","output"):p.add_argument("--"+flag,required=True)
    p.add_argument("--contrast",action="store_true",help="Use already frozen contrast candidate on category-disjoint dev")
    main(p.parse_args())
