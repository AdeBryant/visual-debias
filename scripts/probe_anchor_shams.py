"""Matched-rank/energy second-map shams for frozen raw confidence, development only."""
import argparse,hashlib,io,json,sys,tarfile,time
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from scripts.probe_reliability import SIZE,G,C,RANK,SEED,reverse_rank
from scripts.probe_oxford_reliability import select_indices
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.spair import validation_ids,pair_annotation,grid_centers,nearest_grid_ids
from visual_debias.geometry import resize_map,transform_points
from visual_debias.reliability import separated_margin,percentile_rank,selective_risk,within_pair_risk

SEEDS=(20261225,20261226,20261227)
COVERAGES=(.5,.75,.9,1.)

def confidence(rows):
    h=np.array([r["raw"] for r in rows],bool)
    cat=np.array([r["category"] for r in rows]);pair=np.array([r["pair"] for r in rows])
    v={k:np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    def combos(r):
        strong=r["max"]+r["sep"]+r["reverse"]
        res={"strong":strong/3,"sep":v["sep"],"max":v["max"],"reverse":v["reverse"]}
        for k in v:
            if k.startswith("anchor_"):
                name=k[len("anchor_"):]
                res[name+"_combo"]=(strong+r[k])/4
                res[name+"_robust"]=np.minimum(v["sep"],v[k])
        return res
    global_rank=combos({k:percentile_rank(a) for k,a in v.items()})
    # Deployable per-pair ranking; other pairs do not alter relative ranks.
    within={k:np.empty(len(rows)) for k in v}
    for p in np.unique(pair):
        mask=pair==p
        for k,a in v.items():within[k][mask]=percentile_rank(a[mask])
    local=combos(within)
    return {"n":len(h),"raw_correct":int(h.sum()),"pairs":len(np.unique(pair)),
            "pooled":{k:selective_risk(a,h,cat,COVERAGES) for k,a in global_rank.items()},
            "within":{k:within_pair_risk(a,h,pair,COVERAGES) for k,a in local.items()}}

def main(args,*,extra_score_hook=None,evaluator=confidence,evidence="matched_shams_development_only"):
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    start=time.perf_counter()
    base_path=Path(args.baseline);base=json.loads(base_path.read_text())
    ids=validation_ids(args.spair,per_category=12,seed=20261224);assert ids==base["pair_ids"] and len(ids)==216
    assert base["rank"]==RANK and base["size"]==SIZE
    w=Path(args.weights);assert hashlib.sha256(w.read_bytes()).hexdigest()==base["weight_sha256"]
    energy=json.loads(Path(args.energy).read_text())
    partial=energy["partial_attenuation"];high=energy["random_high_rank"];assert high==69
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
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C))
    blank=fit_blank_basis(encode(np.zeros((SIZE,SIZE,3),np.uint8)),RANK).vectors
    arms={"blank_full":(blank,1.),"blank_partial":(blank,partial)}
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        gaussian=rng.standard_normal((C,RANK))
        r,_=np.linalg.qr(np.hstack((gaussian,rng.standard_normal((C,high-RANK)))))
        arms[f"random20_{seed}"]=(r[:,:RANK],1.)
        arms[f"random69_{seed}"]=(r,1.)
    grid=grid_centers((G,G),(G,G));centers=grid_centers((SIZE,SIZE),(G,G))
    energies={"spair":{},"oxford":{}}
    def package(x,key,dataset):
        # Rank-space factors only; no repeated image encoding for controls.
        factors={k:(x@u,s) for k,(u,s) in arms.items()}
        if key not in energies[dataset]:
            energies[dataset][key]={k:float((a*a).sum(1).mean()*(2*s-s*s)) for k,(a,s) in factors.items()}
        return x,factors
    @lru_cache(maxsize=32)
    def cache(path):
        with Image.open(path) as im:
            im=im.convert("RGB");ss=im.size
            rgb=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
        return ss,package(encode(rgb),path,"spair")
    def scores(src,dst,idx):
        x,ax=src;z,az=dst
        r=x[idx]@z.T;p=r.argmax(1);ar=np.arange(len(idx))
        sv={"max":r[ar,p],"sep":separated_margin(r,grid,p,2.),
            "reverse":-reverse_rank(x,z,idx,p).astype(float)}
        f=None
        for k,(q,s) in ax.items():
            b,_=az[k];alpha=2*s-s*s
            # Exactly equal to two-sided normalized projection cosine.
            q=q[idx]
            qn=1-alpha*np.sum(q*q,1);zn=1-alpha*np.sum(b*b,1)
            assert qn.min()>1e-12 and zn.min()>1e-12
            m=(r-alpha*(q@b.T))/np.sqrt(qn[:,None]*zn[None,:])
            sv["anchor_"+k]=separated_margin(m,grid,p,2.)
            if k=="blank_full":f=m.argmax(1)
        if extra_score_hook is not None:sv.update(extra_score_hook(r,p,ax,az,idx,grid))
        return p,f,sv
    def add(rows,cat,pair,src,dst,idx,t,tc,threshold):
        p,f,sv=scores(src,dst,idx)
        hits=np.linalg.norm(tc[p]-t,axis=1)<=threshold
        fixed=np.linalg.norm(tc[f]-t,axis=1)<=threshold
        for j in range(len(idx)):
            rows.append({"category":cat,"pair":pair,"raw":bool(hits[j]),"fixed":bool(fixed[j]),
                         "scores":{k:float(a[j]) for k,a in sv.items()}})
    sp=[]
    for pair in ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        ss,x=cache(str(paths[0].resolve()));ts,z=cache(str(paths[1].resolve()))
        idx=nearest_grid_ids(q,grid_centers(ss,(G,G)))
        add(sp,cat,pair,x,z,idx,t,grid_centers(ts,(G,G)),.1*scale)
    assert len(sp)==1566
    cache.cache_clear()
    ox=[]
    archives={"bark":(Path(args.bark),5941281,"f631c09a0f43fc1e092203f32f8f27e2e43e59b524918255d45474c50c91ea4f"),
              "graf":(Path(args.graf),8414417,"999871b945ee968a00a0d5f9af957d1382fb9dae1511cdee9553366817b53b5b")}
    for scene,(path,length,sha) in archives.items():
        assert path.stat().st_size==length and hashlib.sha256(path.read_bytes()).hexdigest()==sha
        with tarfile.open(path,"r:gz") as tar:
            members=tar.getmembers()
            expected={f"img{i}.ppm" for i in range(1,7)}|{f"H1to{i}p" for i in range(2,7)}
            assert len(members)==len(expected) and {m.name for m in members}==expected
            assert all(m.isfile() and 0<m.size<=2000000 for m in members)
            def read(i):
                with tar.extractfile(f"img{i}.ppm") as f:
                    with Image.open(io.BytesIO(f.read())) as im:
                        im=im.convert("RGB");ss=im.size
                        rgb=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
                return ss,rgb,package(encode(rgb),f"{scene}/{i}","oxford")
            ss,rgb,x=read(1)
            for i in range(2,7):
                ts,_,z=read(i)
                with tar.extractfile(f"H1to{i}p") as f:H=np.loadtxt(io.BytesIO(f.read()))
                truth=transform_points(centers,resize_map(ts,(SIZE,SIZE))@H@np.linalg.inv(resize_map(ss,(SIZE,SIZE))))
                idx=np.concatenate(list(select_indices(rgb,truth).values()))
                add(ox,scene,f"{scene}/1-{i}",x,z,idx,truth[idx],centers,16+1e-9)
    assert len(ox)==1280
    # Exact query order, correctness and numerical anchor against locked previous records.
    for rows,prior in [(sp,args.spair_prior),(ox,args.oxford_prior)]:
        old=json.loads(Path(prior).read_text())["local_query_records"]
        assert len(rows)==len(old)
        for r,o in zip(rows,old):
            assert all(r[k]==o[k] for k in ("category","pair","raw","fixed"))
            for new,prev in [("max","max"),("sep","sep_margin"),("reverse","reverse_rank"),("anchor_blank_full","fixed_anchor_margin")]:
                assert np.isclose(r["scores"][new],o["signals"][prev],atol=1e-8,rtol=1e-8)
    cats=sorted({r["category"] for r in sp})
    cohorts={"spair":sp,"even":[r for r in sp if r["category"] in cats[::2]],
             "odd":[r for r in sp if r["category"] in cats[1::2]],"oxford":ox,
             **{s:[r for r in ox if r["category"]==s] for s in archives}}
    all_result={k:evaluator(v) for k,v in cohorts.items()}
    es={d:{k:float(np.mean([v[k] for v in im.values()])) for k in arms} for d,im in energies.items()}
    assert len(energies["spair"])==250 and len(energies["oxford"])==12
    assert np.isclose(es["spair"]["blank_partial"],es["spair"]["random20_20261225"],atol=1e-6)
    result={"evidence":evidence,"seed_list":SEEDS,"partial_strength":partial,"energy":es,
            "all":all_result,"elapsed_s":time.perf_counter()-start}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    for k,r in all_result.items():
        print(k,"n",r["n"],"raw",r["raw_correct"],"pairs",r["pairs"])
        for a,v in r["pooled"].items():
            u=r["within"][a]
            print(a,round(v["aurc"],5),round(v["coverage"]["0.5"]["risk"],5),round(u["0.5"]["risk"],5),round(u["0.5"]["pair_macro_risk"],5),u["0.5"]["accepted"])
    print("energy",es,"elapsed",result["elapsed_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","energy","spair","dinov3-repo","weights","bark","graf","spair-prior","oxford-prior","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
