"""Locked new-DIV2K reduced-calibration replication and measured resource cost."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import field_rms,correct_field,match_field_rms
from visual_debias.tile_consistency import overlap_indices
from scripts.probe_calibration_budget import fit,sha
from scripts.probe_tile_consistency import TRAIN,G,T,P,SIZE,C,CAL,LAYOUTS,SEED
IDS=tuple(f"{i:04d}" for i in range(803,894,10))
def main(a):
    start=time.perf_counter();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    prior=json.loads(Path(a.prior).read_text())
    w=Path(a.weights);assert sha(w)=="73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
    sys.path.insert(0,str(Path(a.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vitb16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vitb16(pretrained=False);model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True);model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C)).astype(np.float32)
    images={};valids={};hashes={}
    for id in TRAIN:
        p=Path(a.aerial)/f"train_sat_{id}.tiff";assert sha(p)==prior["hashes"][p.name]
        with Image.open(p) as im:rgb=np.asarray(im)[:SIZE,:SIZE].copy()
        images[id]=rgb;valids[id]=((rgb==255).all(2).reshape(G,P,G,P).mean((1,3))<.99)
    for _ in range(2):encode(images[TRAIN[0]][:T*P,:T*P])
    torch.cuda.synchronize()
    budgets={"full14":CAL,"B9":LAYOUTS["B"]}
    timings={k:[] for k in budgets};fields={};fitstats={}
    reference={}
    # Separate runs, same pretrained model and in-memory source RGB;
    # alternate order by repetition to limit order effects.
    for rep in range(3):
        order=("full14","B9") if rep%2==0 else ("B9","full14")
        for budget in order:
            origins=budgets[budget]
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            t0=time.perf_counter()
            tiles={id:{(y,x):encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P]) for y,x in origins} for id,rgb in images.items()}
            torch.cuda.synchronize();t1=time.perf_counter()
            f,matched,st=fit(tiles,valids,origins,False)
            torch.cuda.synchronize();t2=time.perf_counter()
            stat={"rep":rep,"encodes":len(origins)*len(TRAIN),"encode_s":t1-t0,"fit_s":t2-t1,
                  "total_s":t2-t0,"peak_gpu_allocated_bytes":torch.cuda.max_memory_allocated()}
            timings[budget].append(stat)
            if budget in reference:
                delta=float(np.max(np.abs(reference[budget]-f)));assert delta<1e-7
            else:reference[budget]=f.copy()
            if rep==2:
                tag=budget+"_pair";fields[tag]=f;fields[tag+"_mean"]=matched
                fitstats[tag]={**st,"rms":field_rms(f)}
                # Fixed-effects is a comparator on the same cached crop budget,
                # excluded from resource timing of the original calibrated solve.
                ls,lsmean,lsst=fit(tiles,valids,origins,True)
                tag=budget+"_fixed_effects";fields[tag]=ls;fields[tag+"_mean"]=lsmean
                fitstats[tag]={**lsst,"rms":field_rms(ls)}
            del tiles
            print("resource",budget,stat,flush=True)
    assert np.isclose(field_rms(fields["full14_pair"]),prior["field_rms"]["graph"],atol=1e-7)
    fields["full14_pair_at_B9_rms"]=match_field_rms(fields["full14_pair"],fields["B9_pair"])
    fields["B9_pair_at_full14_rms"]=match_field_rms(fields["B9_pair"],fields["full14_pair"])
    blank=fit_blank_basis(encode(np.zeros((T*P,T*P,3),np.uint8)),20).vectors
    def variants(z):
        return {"raw":z,"blank":unit_rows(z-(z@blank)@blank.T).astype(np.float32),
                **{k:correct_field(z,f).astype(np.float32) for k,f in fields.items()}}
    modes=("raw","blank",*fields);coords=np.stack(np.divmod(np.arange(T*T),T),1)
    cases={}
    for id in IDS:
        p=Path(a.natural)/(id+".png");hashes[id]=sha(p)
        with Image.open(p) as im:im=im.convert("RGB");W,H=im.size;image=np.asarray(im).copy()
        rec={}
        for d in (45,40):
            for tag,dy,dx in (("horizontal",0,d),("vertical",d,0)):
                h=(T+dy)*P;w=(T+dx)*P
                if H<h or W<w:continue
                y0=((H-h)//2)//P*P;x0=((W-w)//2)//P*P
                rgb=image[y0:y0+h,x0:x0+w]
                x=variants(encode(rgb[:T*P,:T*P]))
                z=variants(encode(rgb[dy*P:(dy+T)*P,dx*P:(dx+T)*P]))
                aa,bb,_=overlap_indices((0,0),(dy,dx),(T,T),(h//P,w//P))
                q=np.linspace(0,len(aa)-1,min(128,len(aa)),dtype=int)
                per={}
                for m in modes:
                    hit=near=0
                    for src,dst,i,j in ((x,z,aa,bb),(z,x,bb,aa)):
                        with torch.inference_mode():pred=(torch.from_numpy(src[m][i[q]]).cuda()@torch.from_numpy(dst[m]).cuda().T).argmax(1).cpu().numpy()
                        hit+=int((pred==j[q]).sum());near+=int((np.linalg.norm(coords[pred]-coords[j[q]],axis=1)<=1).sum())
                    per[m]={"n":2*len(q),"exact":hit/(2*len(q)),"near1":near/(2*len(q))}
                rec[f"{d}_{tag}"]=per
        cases[id]={"size":[W,H],"layouts":rec}
        print("image",id,{m:round(float(np.mean([r[m]["exact"] for k,r in rec.items() if k.startswith("45_")])),4) for m in modes} if any(k.startswith("45_") for k in rec) else "no primary orientation",flush=True)
    summary={}
    for d in (45,40):
        by={}
        for id,case in cases.items():
            rs=[v for k,v in case["layouts"].items() if k.startswith(str(d)+"_")]
            if rs:by[id]={m:{k:float(np.mean([r[m][k] for r in rs])) for k in ("exact","near1")} for m in modes}
        summary[str(d)]={"image_n":len(by),"by_image":by,"macro":{m:{k:float(np.mean([r[m][k] for r in by.values()])) for k in ("exact","near1")} for m in modes},
                        "B9_wins_full14":sum(r["B9_pair"]["exact"]>r["full14_pair"]["exact"] for r in by.values())}
    result={"protocol":"new complementary DIV2K cohort; no target fitting","ids":IDS,"hashes":hashes,"fitstats":fitstats,
            "rms_controls":{k:field_rms(v) for k,v in fields.items()},"resource_repeats":timings,
            "resource_median":{b:{k:float(np.median([r[k] for r in rs])) for k in ("encode_s","fit_s","total_s","peak_gpu_allocated_bytes")} for b,rs in timings.items()},
            "cases":cases,"summary":summary,"elapsed_s":time.perf_counter()-start}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print("resource medians",result["resource_median"],flush=True)
    for d,s in summary.items():print("shift",d,s["image_n"],s["macro"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for f in ("aerial","prior","natural","weights","dinov3-repo","output"):p.add_argument("--"+f,required=True)
    main(p.parse_args())
