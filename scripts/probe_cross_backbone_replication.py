"""Locked DIV2K complementary-ID cross-backbone replication; see protocol."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import field_rms,match_field_rms,correct_field
from visual_debias.tile_api import FeatureScene,TileCalibrator
from visual_debias.tile_consistency import overlap_indices
from scripts.probe_tile_consistency import TRAIN,G,T,P,SIZE,CAL,SEED
IDS=tuple(f"{i:04d}" for i in range(806,897,10))
WEIGHTS={"small":("dinov3_vits16","08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d",384),
         "base":("dinov3_vitb16","73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c",768)}
MODES=("raw","blank","matched_mean","graph")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    start=time.perf_counter();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    name,digest,C=WEIGHTS[a.model]
    w=Path(a.weights);assert sha(w)==digest
    prior=json.loads(Path(a.aerial_prior).read_text())
    sys.path.insert(0,str(Path(a.dinov3_repo).resolve()))
    from dinov3.hub import backbones
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=getattr(backbones,name)(pretrained=False)
    model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        assert rgb.shape==(T*P,T*P,3)
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C)).astype(np.float32)
    native=np.zeros((T*T,C));counts=np.zeros(T*T)
    cal=TileCalibrator(f"{name}:{digest}:RGB-imagenet:patch16:tile768",(T,T))
    for id in TRAIN:
        p=Path(a.aerial)/f"train_sat_{id}.tiff"
        assert sha(p)==prior["hashes"][p.name]
        with Image.open(p) as im: rgb=np.asarray(im)[:SIZE,:SIZE].copy()
        valid=((rgb==255).all(2).reshape(G,P,G,P).mean((1,3))<.99)
        tiles={}
        for y,x in CAL:
            z=encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P]);tiles[y,x]=z
            mask=valid[y:y+T,x:x+T].ravel();native[mask]+=z[mask];counts[mask]+=1
        cal.add(FeatureScene(id,(G,G),(T,T),tiles,valid))
    assert (counts>0).all()
    field_obj=cal.fit();field=field_obj.vectors.reshape(T*T,C)
    if a.model=="base":
        assert np.isclose(field_rms(field),prior["field_rms"]["graph"],atol=1e-7)
    pos=native/counts[:,None];pos-=pos.mean(0)
    matched=match_field_rms(pos,field)
    blank=fit_blank_basis(encode(np.zeros((T*P,T*P,3),np.uint8)),20).vectors
    def variants(z):
        return {"raw":z,"blank":unit_rows(z-(z@blank)@blank.T).astype(np.float32),
                "matched_mean":correct_field(z,matched).astype(np.float32),"graph":correct_field(z,field).astype(np.float32)}
    cases={};hashes={};coords=np.stack(np.divmod(np.arange(T*T),T),1)
    for id in IDS:
        p=Path(a.natural)/(id+".png");hashes[id]=sha(p)
        with Image.open(p) as im:im=im.convert("RGB");W,H=im.size;image=np.asarray(im).copy()
        rec={}
        for d in (45,40):
            for mode,dy,dx in (("horizontal",0,d),("vertical",d,0)):
                h=(T+dy)*P;w=(T+dx)*P
                if H<h or W<w:continue
                y0=((H-h)//2)//P*P;x0=((W-w)//2)//P*P
                img=image[y0:y0+h,x0:x0+w]
                x=variants(encode(img[:T*P,:T*P]))
                z=variants(encode(img[dy*P:(dy+T)*P,dx*P:(dx+T)*P]))
                aa,bb,_=overlap_indices((0,0),(dy,dx),(T,T),(h//P,w//P))
                q=np.linspace(0,len(aa)-1,min(128,len(aa)),dtype=int);r={}
                for k in MODES:
                    hits=near=0
                    for src,dst,i,j in ((x[k],z[k],aa,bb),(z[k],x[k],bb,aa)):
                        with torch.inference_mode():pred=(torch.from_numpy(src[i[q]]).cuda()@torch.from_numpy(dst).cuda().T).argmax(1).cpu().numpy()
                        hits+=int((pred==j[q]).sum())
                        near+=int((np.linalg.norm(coords[pred]-coords[j[q]],axis=1)<=1.).sum())
                    yy,xx=np.divmod(bb,T);wrong=bb+(4 if dy else 4*T);ok=(xx+4<T) if dy else (yy+4<T)
                    r[k]={"n":2*len(q),"exact":hits/(2*len(q)),"near1":near/(2*len(q)),
                          "overlap_drift":float((1-(x[k][aa]*z[k][bb]).sum(1)).mean()),
                          "wrong_drift":float((1-(x[k][aa[ok]]*z[k][wrong[ok]]).sum(1)).mean())}
                rec[f"{d}_{mode}"]=r
        cases[id]={"size":[W,H],"layouts":rec}
        print(id,{k:round(float(np.mean([r[k]["exact"] for r in rec.values()])),4) for k in MODES} if rec else "no feasible layout",flush=True)
    summary={}
    for d in (45,40):
        by={}
        for id,case in cases.items():
            rs=[v for k,v in case["layouts"].items() if k.startswith(str(d)+"_")]
            if rs:by[id]={m:{q:float(np.mean([r[m][q] for r in rs])) for q in ("exact","near1","overlap_drift","wrong_drift")} for m in MODES}
        summary[str(d)]={"image_n":len(by),"by_image":by,
                         "macro":{m:{q:float(np.mean([r[m][q] for r in by.values()])) for q in ("exact","near1","overlap_drift","wrong_drift")} for m in MODES},
                         "wins":sum(r["graph"]["exact"]>r["matched_mean"]["exact"] for r in by.values())}
    result={"model":a.model,"weights_sha256":digest,"calibration_ids":TRAIN,"field_rms":field_rms(field),
            "ids":IDS,"hashes":hashes,"cases":cases,"summary":summary,"elapsed_s":time.perf_counter()-start}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    for d,r in summary.items():print(d,r["image_n"],r["wins"],r["macro"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",choices=WEIGHTS,required=True)
    for f in ("aerial","aerial-prior","natural","weights","dinov3-repo","output"):p.add_argument("--"+f,required=True)
    main(p.parse_args())
