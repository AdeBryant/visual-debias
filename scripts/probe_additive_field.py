"""Few-image matched-content additive-field probe, category-disjoint DEV only."""
import argparse,hashlib,io,json,sys,tarfile,time
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from visual_debias.additive_field import translation_edges,fit_field,field_rms,match_field_rms,correct_field
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids,portable_annotation_name
from visual_debias.geo_ambiguity import group_siblings,geometry_example
from visual_debias.geometry import transform_points,grid_oracle,summarize_geometry
from scripts.probe_origin import SIZE,GRID,STRIDE,C,RANK,SEED
from scripts.probe_oxford_real import warp,transforms,select_indices,sanity

SHIFTS=((0,1),(0,-1),(1,0),(-1,0),(0,4),(0,-4),(4,0),(-4,0))
EVAL_SHIFTS=((0,2),(0,-2),(2,0),(-2,0))

def shift_image(rgb,dy,dx):
    out=np.zeros_like(rgb);h,w=rgb.shape[:2];y=dy*STRIDE;x=dx*STRIDE
    a,b=max(0,-y),min(h,h-y);c,d=max(0,-x),min(w,w-x)
    out[a+y:b+y,c+x:d+x]=rgb[a:b,c:d]
    return out

def main(args):
    C=384 if args.backbone=='small' else 768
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
    weight=Path(args.weights);weight_sha=hashlib.sha256(weight.read_bytes()).hexdigest()
    expected_weight=base["weight_sha256"] if args.backbone=="small" else "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
    assert weight_sha==expected_weight
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16,dinov3_vitb16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=(dinov3_vits16 if args.backbone=='small' else dinov3_vitb16)(pretrained=False)
    model.load_state_dict(torch.load(str(weight),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C))
    def read(path):
        with Image.open(path) as im:
            im=im.convert("RGB");return im.size,np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
    n=GRID*GRID;shape=(GRID,GRID)
    blank_f=encode(np.zeros((SIZE,SIZE,3),np.uint8));blank=fit_blank_basis(blank_f,RANK).vectors
    blank_ratio=fit_blank_basis(blank_f,int(round(C*.1))).vectors
    edges=[translation_edges(shape,dy,dx) for dy,dx in SHIFTS]
    observations=[np.zeros((len(a),C),float) for a,b in edges]
    native=np.zeros((n,C));aug=np.zeros_like(native);count=np.zeros(n)
    for cat,path in cal:
        _,rgb=read(path);x=encode(rgb);native+=x;aug+=x;count+=1
        blocks=rgb.reshape(GRID,STRIDE,GRID,STRIDE,3).transpose(0,2,1,3,4).reshape(n,STRIDE,STRIDE,3)
        for i,((dy,dx),(a,b)) in enumerate(zip(SHIFTS,edges)):
            moved=shift_image(rgb,dy,dx)
            mb=moved.reshape(GRID,STRIDE,GRID,STRIDE,3).transpose(0,2,1,3,4).reshape(n,STRIDE,STRIDE,3)
            assert np.array_equal(blocks[a],mb[b])
            z=encode(moved);observations[i]+=z[b]-x[a];aug[b]+=z[b];count[b]+=1
    field,fit_stats=fit_field(n,np.concatenate([a for a,b in edges]),np.concatenate([b for a,b in edges]),np.concatenate(observations)/len(cal))
    native/=len(cal);pos=native-native.mean(0);aug/=count[:,None];aug_pos=aug-aug.mean(0)
    blank_pos=blank_f-blank_f.mean(0)
    shuffled=field[np.random.default_rng(SEED).permutation(n)]
    fields={"bfd_full":native,"bfd_pos":pos,"bfd_aug_pos":aug_pos,"blank_pos":blank_pos,
            "graph":field,"graph_shuffle":shuffled,"matched_bfd_pos":match_field_rms(pos,field),
            "matched_bfd_aug":match_field_rms(aug_pos,field),"matched_blank_pos":match_field_rms(blank_pos,field)}
    assert np.allclose(field.mean(0),0.,atol=1e-10) and np.isclose(field_rms(shuffled),field_rms(field))
    tags=("raw","blank_projection","blank_projection_10pct",*fields.keys())
    def corrected(x):
        return {"raw":x,"blank_projection":unit_rows(x-(x@blank)@blank.T),
                "blank_projection_10pct":unit_rows(x-(x@blank_ratio)@blank_ratio.T),
                **{k:correct_field(x,v) for k,v in fields.items()}}
    # Same verified DEV annotation metadata for contextual evaluation.
    groups=json.loads(Path(args.groups).read_text())["groups"];p_root=Path(args.spair)
    ann={p:json.loads((p_root/"PairAnnotation/val"/portable_annotation_name(p)).read_text()) for p in use_ids}
    def name(a,role):return "SPair-71k/ImageAnnotation/"+a["category"]+"/"+a[role+"_imname"].replace(".jpg",".json")
    expected={name(a,role) for a in ann.values() for role in ("src","trg")}
    assert len(expected)==127
    archive=Path(args.archive);assert archive.stat().st_size==226961117
    assert hashlib.sha256(archive.read_bytes()).hexdigest()=="d145eebe4d7d02ff0b9e2746dd3d72cfcb872df0dcfd6f3227576eb594408809"
    with tarfile.open(archive,"r:gz") as tar:
        members=[m for m in tar.getmembers() if m.name in expected]
        assert len(members)==len(expected) and {m.name for m in members}==expected and all(m.isfile() and m.size<=10000 for m in members)
        image_ann={m.name:json.load(tar.extractfile(m)) for m in members}
    @lru_cache(maxsize=12)
    def cache(path):
        ss,rgb=read(path);return ss,corrected(encode(rgb))
    rows=[]
    for pair in use_ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        a=ann[pair];s=image_ann[name(a,"src")];d=image_ann[name(a,"trg")]
        gap=abs(s["azimuth_id"]-d["azimuth_id"]);gap=min(gap,8-gap)
        ss,x=cache(str(paths[0]));ts,z=cache(str(paths[1]))
        sc=grid_centers(ss,shape);tc=grid_centers(ts,shape);idx=nearest_grid_ids(q,sc)
        scores={k:x[k][idx]@z[k].T for k in tags}
        for i,j in enumerate(map(int,a["kps_ids"])):
            assert s["kps"][str(j)]==a["src_kps"][i] and d["kps"][str(j)]==a["trg_kps"][i]
            sib=group_siblings(j,d["kps"],groups[cat]);siblings=[d["kps"][str(l)] for l in sib]
            rows.append({"pair":pair,"category":cat,"geo":bool(sib),"high":gap>=3,
                         "arms":{k:geometry_example(v[i],tc,t[i],siblings,.1*scale) for k,v in scores.items()}})
    assert len(rows)==778
    if args.backbone=="small":assert sum(r["arms"]["raw"]["hit"] for r in rows)==422 and sum(r["arms"]["blank_projection"]["hit"] for r in rows)==399
    def summary(rows):
        out={}
        for k in tags:
            h=np.array([r["arms"][k]["hit"] for r in rows],bool);rh=np.array([r["arms"]["raw"]["hit"] for r in rows],bool)
            p=np.array([r["pair"] for r in rows]);c=np.array([r["category"] for r in rows]);d=h.astype(float)-rh
            out[k]={"n":len(h),"correct":int(h.sum()),"micro":float(h.mean()),
                    "pair_macro":float(np.mean([h[p==v].mean() for v in np.unique(p)])),
                    "fix":int((~rh&h).sum()),"harm":int((rh&~h).sum()),
                    "sibling_only":int(sum(r["arms"][k]["sibling_only"] for r in rows)),
                    "category_delete_net_range":[min(int(d[c!=v].sum()) for v in np.unique(c)),max(int(d[c!=v].sum()) for v in np.unique(c))]}
        return out
    sem={k:summary(v) for k,v in {"all":rows,"geo":[r for r in rows if r["geo"]],"non_geo":[r for r in rows if not r["geo"]],
                                    "high_pose":[r for r in rows if r["high"]],"low_pose":[r for r in rows if not r["high"]]}.items()}
    cache.cache_clear()
    # Held-out photo geometry: exact aligned shifts not used in field fit, and
    # the already frozen rotation/affine/perspective oracle grid check.
    shift_stats={k:[] for k in tags};geo_stats={k:[] for k in tags}
    centers=grid_centers((SIZE,SIZE),shape)
    for cat,path in evaluation:
        _,rgb=read(path);x=corrected(encode(rgb))
        for dy,dx in EVAL_SHIFTS:
            a,b=translation_edges(shape,dy,dx);z=corrected(encode(shift_image(rgb,dy,dx)))
            # Only evaluation: same fixed pixels; wrong match offset four tokens
            # along orthogonal axis, retain equal aligned/wrong count.
            by,bx=np.divmod(b,GRID);wrong=b+(4 if dy else 4*GRID)
            ok=(bx+4<GRID) if dy else (by+4<GRID)
            a,b,wrong=a[ok],b[ok],wrong[ok]
            for k in tags:
                aligned=1-(x[k][a]*z[k][b]).sum(1);mismatch=1-(x[k][a]*z[k][wrong]).sum(1)
                shift_stats[k].append((float(aligned.mean()),float(mismatch.mean())))
        for name,H in transforms().items():
            truth=transform_points(centers,H);q=np.concatenate(list(select_indices(rgb,truth).values()))
            z=corrected(encode(warp(rgb,H)))
            for k in tags:
                pred=(x[k][q]@z[k].T).argmax(1);e,o=grid_oracle(truth[q],centers,pred)
                geo_stats[k].append(summarize_geometry(e,o))
    shifts={k:{"aligned_drift":float(np.mean([v[0] for v in vs])),"wrong_drift":float(np.mean([v[1] for v in vs]))} for k,vs in shift_stats.items()}
    geom={k:{"n_cases":len(vs),"mean_error":float(np.mean([v["mean_error"] for v in vs])),
              "p90_excess_case_macro":float(np.mean([v["p90_excess"] for v in vs])),
              "hit16":float(np.mean([v["16"]["hit"] for v in vs]))} for k,vs in geo_stats.items()}
    result={"evidence":"cross_view_additive_position_field_few_calibration_category_disjoint_dev","backbone":args.backbone,"weight_sha256":weight_sha,"channels":C,"ratio_rank":int(round(C*.1)),"calibration_photos":len(cal),
            "calibration_shifts":SHIFTS,"evaluation_shifts":EVAL_SHIFTS,"fit_stats":fit_stats,
            "field_rms":{k:field_rms(v) for k,v in fields.items()},"semantic":sem,"shift":shifts,"geometry":geom,
            "elapsed_s":time.perf_counter()-start}
    with output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print("fit",fit_stats,"rms",result["field_rms"])
    for k,vals in sem.items():print(k,[(a,v["correct"],round(v["pair_macro"],4),v["sibling_only"],v["category_delete_net_range"]) for a,v in vals.items()])
    print("shift",shifts);print("geometry",geom);print("seconds",result["elapsed_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","prior","spair","dinov3-repo","weights","archive","groups","output"):p.add_argument("--"+flag,required=True)
    p.add_argument('--backbone',choices=['small','base'],default='small')
    main(p.parse_args())
