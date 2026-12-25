"""Development-only calibration budget and fixed-effects comparator."""
import argparse,hashlib,json,sys,time
from pathlib import Path
from itertools import combinations,product
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import field_rms,match_field_rms,correct_field
from visual_debias.tile_consistency import overlap_indices,fit_weighted_tile_field
from scripts.probe_tile_consistency import TRAIN,VALID,G,T,P,SIZE,C,CAL,LAYOUTS,SEED

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fit(tiles,valids,origins,multiplicity):
    acc={};native=np.zeros((T*T,C));cnt=np.zeros(T*T)
    for id,features in tiles.items():
        valid=valids[id].reshape(G,G);cover=np.zeros((G,G),int)
        for y,x in origins:
            cover[y:y+T,x:x+T]+=valid[y:y+T,x:x+T]
            ok=valid[y:y+T,x:x+T].ravel();native[ok]+=features[y,x][ok];cnt[ok]+=1
        for a,b in combinations(origins,2):
            ia,ib,p=overlap_indices(a,b,(T,T),(G,G));ok=valid.ravel()[p]
            if not ok.any():continue
            d=(b[0]-a[0],b[1]-a[1])
            if d not in acc:acc[d]=[ia,ib,np.zeros((len(ia),C)),np.zeros(len(ia))]
            aa,bb,s,n=acc[d];assert np.array_equal(aa,ia) and np.array_equal(bb,ib)
            weights=1./cover.ravel()[p[ok]] if multiplicity else np.ones(ok.sum())
            s[ok]+=weights[:,None]*(features[b][ib[ok]].astype(float)-features[a][ia[ok]])
            n[ok]+=weights
    assert np.all(cnt>0)
    src=[];dst=[];diff=[];weights=[]
    for i,j,s,n in acc.values():
        ok=n>0;src.append(i[ok]);dst.append(j[ok]);diff.append(s[ok]/n[ok,None]);weights.append(n[ok])
    field,stats=fit_weighted_tile_field(T*T,np.concatenate(src),np.concatenate(dst),np.concatenate(diff),np.concatenate(weights))
    mean=native/cnt[:,None];mean-=mean.mean(0)
    return field,match_field_rms(mean,field),stats

def main(a):
    t0=time.perf_counter();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    prior=json.loads(Path(a.prior).read_text());old=json.loads(Path(a.dev_prior).read_text())
    w=Path(a.weights);assert sha(w)=="73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
    sys.path.insert(0,str(Path(a.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vitb16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vitb16(pretrained=False);model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True);model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C)).astype(np.float32)
    hashes={}
    def read(split,id):
        p=Path(a.data)/f"{split}_sat_{id}.tiff";hashes[p.name]=sha(p)
        assert hashes[p.name]==(prior if split=="train" else old)["hashes"][p.name]
        with Image.open(p) as im:rgb=np.asarray(im)[:SIZE,:SIZE].copy()
        valid=((rgb==255).all(2).reshape(G,P,G,P).mean((1,3))<.99)
        return rgb,valid
    train={};valids={}
    for id in TRAIN:
        rgb,valid=read("train",id);valids[id]=valid
        train[id]={(y,x):encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P]) for y,x in CAL}
    fields={};fitstats={}
    for budget,origins in (("full14",CAL),("B9",LAYOUTS["B"])):
        for name,mult in (("pair",False),("fixed_effects",True)):
            begin=time.perf_counter();field,matched,st=fit(train,valids,origins,mult)
            tag=budget+"_"+name;fields[tag]=field;fields[tag+"_mean"]=matched
            fitstats[tag]={**st,"rms":field_rms(field),"matched_rms":field_rms(matched),"tiles_per_scene":len(origins),"fit_seconds":time.perf_counter()-begin}
    assert np.isclose(field_rms(fields["full14_pair"]),prior["field_rms"]["graph"],atol=1e-7)
    del train
    blank=fit_blank_basis(encode(np.zeros((T*P,T*P,3),np.uint8)),20).vectors
    def variants(z):
        return {"raw":z,"blank":unit_rows(z-(z@blank)@blank.T).astype(np.float32),**{k:correct_field(z,f).astype(np.float32) for k,f in fields.items()}}
    modes=("raw","blank",*fields);coords=np.stack(np.divmod(np.arange(T*T),T),1)
    cases={}
    for id in VALID:
        rgb,valid=read("valid",id)
        tiles={(y,x):variants(encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P])) for y,x in LAYOUTS["D"]}
        rec={m:{r:{"n":0,"hit":0,"near":0} for r in ("edge","diagonal")} for m in modes}
        for oa,ob in combinations(LAYOUTS["D"],2):
            ia,ib,p=overlap_indices(oa,ob,(T,T),(G,G));ok=valid.ravel()[p];i,j=ia[ok],ib[ok]
            if not len(i):continue
            q=np.linspace(0,len(i)-1,min(128,len(i)),dtype=int)
            axis="diagonal" if oa[0]!=ob[0] and oa[1]!=ob[1] else "edge"
            for src,dst,aa,bb in ((oa,ob,i,j),(ob,oa,j,i)):
                y,x=dst;candidates=np.flatnonzero(valid[y:y+T,x:x+T].ravel())
                for m in modes:
                    with torch.inference_mode():rank=(torch.from_numpy(tiles[src][m][aa[q]]).cuda()@torch.from_numpy(tiles[dst][m][candidates]).cuda().T).argmax(1).cpu().numpy()
                    pred=candidates[rank]
                    r=rec[m][axis];r["n"]+=len(q);r["hit"]+=int((pred==bb[q]).sum());r["near"]+=int((np.linalg.norm(coords[pred]-coords[bb[q]],axis=1)<=1).sum())
        for per in rec.values():
            for r in per.values():
                r["exact"]=r["hit"]/max(1,r["n"]);r["near1"]=r["near"]/max(1,r["n"])
        cases[id]=rec
        print(id,{m:round(r["edge"]["exact"],4) for m,r in rec.items()},flush=True)
    macro={m:{axis:{k:float(np.mean([v[m][axis][k] for v in cases.values()])) for k in ("exact","near1","n")} for axis in ("edge","diagonal")} for m in modes}
    result={"evidence":"development-only calibration budget/analytic fixed-effects control; prior-seen validation, no new test access","hashes":hashes,"fit":fitstats,"cases":cases,"macro":macro,"elapsed_s":time.perf_counter()-t0}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    print("fit",fitstats,flush=True);print("macro",macro,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for f in ("data","prior","dev-prior","dinov3-repo","weights","output"):p.add_argument("--"+f,required=True)
    main(p.parse_args())
