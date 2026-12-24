"""Blind two-scene registration gate. Reference H is opened only after all fits."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib,json
from pathlib import Path
import sys,time,io,tarfile
import numpy as np
from PIL import Image
import torch
import cv2
from visual_debias.registration import source_interior,reference_transfer,reference_inliers,spread
from scripts.probe_origin import SIZE,GRID,STRIDE,C,RANK,SEED,OFFSETS,shifted_rope,basis_from_moment
from scripts.probe_shift import translate
from scripts.probe_energy import gaussian_decode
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

def main(args,*,ranked=False,local=False):
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    start=time.perf_counter();sanity();cv2.setNumThreads(1)
    fit_seeds=(0,1,2);threshold=8.;iterations=5000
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
    archives={"bark":(Path(args.bark),5941281,"f631c09a0f43fc1e092203f32f8f27e2e43e59b524918255d45474c50c91ea4f"),
              "graf":(Path(args.graf),8414417,"999871b945ee968a00a0d5f9af957d1382fb9dae1511cdee9553366817b53b5b")}
    # Blind source lattice and all target tokens, fixed in advance.
    query=source_interior((GRID,GRID),margin=5)
    assert len(query)==1444 and len(centers)==2304
    selected=("blank_full","contrast_full","contrast_matched","random_full")
    cases={};local_info={}
    def fit(a,b,seed,arm):
        if len(a)<4 or len(np.unique(a,axis=0))<4 or len(np.unique(b,axis=0))<4:
            return None,None
        p=cv2.UsacParams()
        p.threshold=threshold;p.maxIterations=iterations;p.confidence=.99;p.randomGeneratorState=seed
        p.sampler=cv2.SAMPLING_PROSAC if arm.endswith('_prosac') else cv2.SAMPLING_UNIFORM;p.score=cv2.SCORE_METHOD_MAGSAC;p.isParallel=False
        try:return cv2.findHomography(a.astype(np.float64),b.astype(np.float64),p)
        except cv2.error:return None,None
    sift=cv2.SIFT_create()
    bf=cv2.BFMatcher(cv2.NORM_L2)
    def sift_features(rgb):
        return sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),None)
    def sift_matches(src,dst,A,B):
        ka,da=src;kb,db=dst
        if da is None or db is None or len(db)<2:return np.zeros((0,2)),np.zeros((0,2))
        good=[knn[0] for knn in bf.knnMatch(da,db,k=2) if len(knn)==2 and knn[0].distance<.75*knn[1].distance]
        if not good:return np.zeros((0,2)),np.zeros((0,2))
        a=np.array([ka[m.queryIdx].pt for m in good]);b=np.array([kb[m.trainIdx].pt for m in good])
        return transform_points(a,A),transform_points(b,B)
    def maps(x,z):
        a=x@z.T;ms={"raw":a}
        for tag in selected:
            base_name,strength=specs[tag];u=bases[base_name];alpha=2*strength-strength**2
            sx=x@u;tz=z@u
            norm=np.sqrt(1-alpha*(sx*sx).sum(1)[:,None])*np.sqrt(1-alpha*(tz*tz).sum(1)[None,:])
            assert norm.min()>1e-8
            ms[tag]=(a-alpha*sx@tz.T)/norm
        return ms
    def propose(score):
        s=score[query];pred=s.argmax(1)
        reverse=score.argmax(0)
        mutual=reverse[pred]==query
        return {"grid":(centers[query],centers[pred]),
                "mutual":(centers[query[mutual]],centers[pred[mutual]]),
                "gaussian":(centers[query],gaussian_decode(s,centers,gridxy))}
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
                        im=im.convert("RGB");native=np.asarray(im).copy()
                        return im.size,native,np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
            ss,native,rgb=read_im(1);x=encode(rgb);sf=sift_features(native);A=resize_map(ss,(SIZE,SIZE))
            for i in range(2,7):
                ts,tnative,zrgb=read_im(i);z=encode(zrgb);tf=sift_features(tnative);B=resize_map(ts,(SIZE,SIZE))
                proposals={"sift_native_ratio":sift_matches(sf,tf,A,B)}
                score_maps=maps(x,z)
                for k,m in score_maps.items():
                    proposals.update({k+"_"+j:v for j,v in propose(m).items()})
                if ranked:
                    from scripts.probe_registration_ranking import ranked_proposals
                    proposals.update(ranked_proposals(score_maps,query,centers,gridxy))
                if local:
                    from scripts.probe_local_registration import local_proposals
                    proposed,info=local_proposals(score_maps,query,centers,gridxy)
                    proposals.update(proposed);local_info[f'{scene}/1-{i}']=info
                # All blind fits, before reading reference H.
                fits={k:[fit(a,b,seed,k) for seed in fit_seeds] for k,(a,b) in proposals.items()}
                with tar.extractfile(f"H1to{i}p") as f:H=np.loadtxt(io.BytesIO(f.read()))
                truth=B@H@np.linalg.inv(A)
                if scene=="graf" and i==3:assert np.allclose(transform_points([[383.5,383.5]],truth),[[368.12558948,403.00096417]],atol=1e-6)
                result={}
                for k,(a,b) in proposals.items():
                    gt=reference_inliers(a,b,truth,threshold)
                    gsrc=spread(a[gt]);gdst=spread(b[gt])
                    row={"n":len(a),"source":spread(a),"target":spread(b),"true_n":int(gt.sum()),
                         "true_fraction":float(gt.mean()) if len(a) else 0.,"true_src":gsrc,"true_dst":gdst,"fits":[]}
                    for estimate,mask in fits[k]:
                        m=reference_transfer(estimate,truth)
                        good=mask.ravel().astype(bool) if mask is not None and mask.size==len(a) else np.zeros(len(a),bool)
                        m.update({"fit_inliers":int(good.sum()),"actual_true_fit_inliers":int((good & gt).sum()),
                                  "fit_src":spread(a[good]),"fit_dst":spread(b[good])})
                        row["fits"].append(m)
                    # Post-hoc oracle attribution, never part of system or reported success.
                    if not all(m["success8"] for m in row["fits"]):
                        if gt.sum()>=4 and min(gsrc["distinct"],gdst["distinct"],gsrc["tiles"],gdst["tiles"])>=4:
                            try:oracle,_=cv2.findHomography(a[gt],b[gt],0)
                            except cv2.error:oracle=None
                            row["oracle_attribution_only"]=reference_transfer(oracle,truth)
                        else:row["oracle_attribution_only"]={"status":"skipped_insufficient_well_spread_true_matches"}
                    if k.endswith("_prosac"):
                        row["prefix_true_fraction"]={str(q):float(gt[:max(1,int(q*len(gt)))].mean()) for q in (.1,.25,.5)}
                    result[k]=row
                cases[f"{scene}/1-{i}"]=result
                print(scene,i,[(k,v["n"],v["true_n"],sum(m["success8"] for m in v["fits"]),
                                [round(m["p90"],1) if m["p90"] is not None else None for m in v["fits"]]) for k,v in result.items()])
    assert len(cases)==10
    summary={}
    for scene in archives:
        pairs=[v for k,v in cases.items() if k.startswith(scene+"/")]
        summary[scene]={}
        for arm in pairs[0]:
            rows=[p[arm] for p in pairs]
            fs=[m for r in rows for m in r["fits"]]
            # No choosing best seed; keep failures in fixed denominator.
            summary[scene][arm]={"pairs":len(rows),"fits":len(fs),"all_seed_success8_pairs":sum(all(m["success8"] for m in r["fits"]) for r in rows),
                                 "success8":sum(m["success8"] for m in fs),"success16":sum(m["success16"] for m in fs),
                                 "valid":sum(m["status"]=="valid" for m in fs),
                                 "median_valid_p90":float(np.median([m["p90"] for m in fs if m["p90"] is not None])) if any(m["p90"] is not None for m in fs) else None,
                                 "mean_true_fraction":float(np.mean([r["true_fraction"] for r in rows]))}
    result={"evidence":"blind_oxford_two_scene_local_geometry" if local else ("blind_oxford_two_scene_registration_rank_gate" if ranked else "blind_oxford_two_scene_registration"),"fitter":"cv2.UsacParams uniform/PROSAC (suffix), MAGSAC, threshold8 normalized square coordinates",
            "opencv":cv2.__version__,"seeds":fit_seeds,"iterations":iterations,"threshold":threshold,
            "queries":len(query),"prior_sha256":hashlib.sha256(prior_path.read_bytes()).hexdigest(),
            "frozen_sha256":hashlib.sha256(gatepath.read_bytes()).hexdigest(),"cases":cases,"summary":summary,"local_info":local_info,
            "elapsed_s":time.perf_counter()-start}
    with output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    for scene,s in summary.items():print(scene,[(k,v["success8"],v["success16"],round(v["mean_true_fraction"],3),v["all_seed_success8_pairs"]) for k,v in s.items()])
    print("seconds",result["elapsed_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","prior","frozen","spair","dinov3-repo","weights","bark","graf","output"):p.add_argument("--"+flag,required=True)
    p.add_argument("--contrast",action="store_true",help="Use already frozen contrast candidate")
    p.add_argument("--ranked",action="store_true",help="Add frozen confidence-ranked PROSAC controls")
    p.add_argument('--local',action='store_true',help='Add fixed local affinity diagnostic')
    args=p.parse_args();main(args,ranked=args.ranked,local=args.local)
