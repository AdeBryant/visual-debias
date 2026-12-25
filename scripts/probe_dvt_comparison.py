"""Development-only direct public DVT baseline on its supported DINOv2-S grid.

Requires separately obtained checkpoint files and official MIT DVT source.
No automatic downloads, no upstream code bundled, no training on target.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
from itertools import product
import numpy as np
from PIL import Image
import torch
import timm
from safetensors.torch import load_file
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import match_field_rms,correct_field,field_rms
from visual_debias.tile_api import FeatureScene,TileCalibrator
from visual_debias.tile_consistency import overlap_indices
from visual_debias.torch_adapter import TorchPositionField
from scripts.probe_tile_consistency import TRAIN,VALID,SEED
T=37;P=14;G=71;C=384;SIZE=G*P
CAL=tuple(product((0,15,34),repeat=2))
ENCODER="timm:vit_small_patch14_dinov2.lvd142m:04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081:RGB-imagenet:patch14:tile518"
BLOB={"dvt/models/online_denoiser.py":"a4ca62e27e063a5d69522a9eb04c119c35985ffd",
      "dvt/models/vit_wrapper.py":"adf0e3d71467b4273e49712a3855c709ac048f77",
      "LICENSE":"0fff81681d3d8545ad999c2d1297959900461b7c"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def blobsha(p):
    b=p.read_bytes()
    return hashlib.sha1(f"blob {len(b)}".encode()+b"\0"+b).hexdigest()
def main(a):
    t0=time.perf_counter();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    assert timm.__version__=="1.0.8", "Pinned local timm version for development"
    root=Path(a.dvt_source).resolve()
    for rel,h in BLOB.items():assert blobsha(root/rel)==h
    sys.path.insert(0,str(root))
    from dvt.models import online_denoiser
    assert Path(online_denoiser.__file__).resolve()==(root/"dvt/models/online_denoiser.py").resolve()
    b=Path(a.backbone);d=Path(a.denoiser)
    assert sha(b)=="04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
    assert sha(d)=="c066cf26c8f7ad78666ee8ebbb4d299223ffcadd1485acc4d590dc710b322eb7"
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=timm.create_model("vit_small_patch14_dinov2.lvd142m",pretrained=False,num_classes=0,dynamic_img_size=True,dynamic_img_pad=False)
    model.load_state_dict(load_file(str(b)),strict=True);model=model.cuda().eval()
    den=online_denoiser.Denoiser(noise_map_height=T,noise_map_width=T,feat_dim=C,vit=None,num_blocks=1)
    ckpt=torch.load(str(d),map_location="cpu",weights_only=True)
    den.load_state_dict(ckpt["denoiser"],strict=True);den=den.cuda().eval()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def raw_tensor(rgb):
        assert rgb.shape==(T*P,T*P,3)
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255
        with torch.inference_mode():
            f=model.forward_intermediates((x-mean)/std,[11],norm=True,output_fmt="NCHW",intermediates_only=True)[0]
        f=f[0].permute(1,2,0).contiguous();assert f.shape==(T,T,C) and torch.isfinite(f).all()
        return f
    def norm_numpy(f):return unit_rows(f.detach().float().cpu().numpy().reshape(-1,C)).astype(np.float32)
    def dvt_tensor(f):
        with torch.inference_mode():return torch.nn.functional.normalize(den(f[None])[0],dim=-1)
    smoke=raw_tensor(np.zeros((T*P,T*P,3),np.uint8))
    assert torch.isfinite(dvt_tensor(smoke)).all()
    if a.preflight_only:
        result={"evidence":"strict checkpoint load and zero-input shape only","backbone_sha256":sha(b),"denoiser_sha256":sha(d),"shape":list(smoke.shape),"timm":timm.__version__,"torch":torch.__version__}
        with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
        print(result,flush=True);return
    prior=json.loads(Path(a.prior).read_text());dev_prior=json.loads(Path(a.dev_prior).read_text());hashes={}
    def read(split,id):
        p=Path(a.aerial)/f"{split}_sat_{id}.tiff";hashes[p.name]=sha(p)
        assert hashes[p.name]==(prior if split=="train" else dev_prior)["hashes"][p.name]
        with Image.open(p) as im:return np.asarray(im).copy()
    def center(image,h,w):
        y=((image.shape[0]-h)//2)//P*P;x=((image.shape[1]-w)//2)//P*P
        if min(y,x)<0:raise ValueError("Image too small")
        return image[y:y+h,x:x+w]
    def valid(rgb):
        H,W=rgb.shape[:2]
        return (rgb==255).all(2).reshape(H//P,P,W//P,P).mean((1,3))<.99
    cal=TileCalibrator(ENCODER,(T,T));native=np.zeros((T*T,C));counts=np.zeros(T*T);preloaded=None
    for id in TRAIN:
        rgb=center(read("train",id),SIZE,SIZE);v=valid(rgb);tiles={}
        for y,x in CAL:
            t=raw_tensor(rgb[y*P:(y+T)*P,x*P:(x+T)*P])
            if preloaded is None:preloaded=t
            z=norm_numpy(t);tiles[y,x]=z
            ok=v[y:y+T,x:x+T].ravel();native[ok]+=z[ok];counts[ok]+=1
        cal.add(FeatureScene(id,(G,G),(T,T),tiles,v))
    assert np.all(counts>0)
    f=cal.fit();pos=native/counts[:,None];pos-=pos.mean(0);matched=match_field_rms(pos,f.vectors)
    blank=fit_blank_basis(norm_numpy(smoke),20).vectors
    resident=TorchPositionField(f,device="cuda")
    def graph_tensor(x):return resident.apply(x,encoder_id=ENCODER)
    parity=float(np.max(np.abs(graph_tensor(preloaded).cpu().numpy()-f.apply(preloaded.cpu().numpy(),encoder_id=ENCODER))))
    assert parity<1e-6
    times={}
    for name,func in (("raw",lambda x:torch.nn.functional.normalize(x,dim=-1)),("graph",graph_tensor),("DVT",dvt_tensor)):
        for _ in range(5):func(preloaded)
        torch.cuda.synchronize();samples=[]
        for _ in range(20):
            torch.cuda.synchronize();t=time.perf_counter();y=func(preloaded);torch.cuda.synchronize()
            samples.append(1000*(time.perf_counter()-t))
        times[name]={"median_ms":float(np.median(samples)),"p90_ms":float(np.percentile(samples,90))}
    def variants(rgb):
        t=raw_tensor(rgb);z=norm_numpy(t)
        return {"raw":z,"blank":unit_rows(z-(z@blank)@blank.T).astype(np.float32),
                "matched_mean":correct_field(z,matched).astype(np.float32),"graph":correct_field(z,f.vectors).astype(np.float32),
                "DVT":norm_numpy(dvt_tensor(t))}
    modes=("raw","blank","matched_mean","graph","DVT")
    coords=np.stack(np.divmod(np.arange(T*T),T),1);cases={}
    for id in VALID:
        image=read("valid",id);rec={}
        for shift in (34,29):
            for orient,dy,dx in (("horizontal",0,shift),("vertical",shift,0)):
                h=(T+dy)*P;w=(T+dx)*P;rgb=center(image,h,w);v=valid(rgb)
                x=variants(rgb[:T*P,:T*P]);z=variants(rgb[dy*P:(dy+T)*P,dx*P:(dx+T)*P])
                va=v[:T,:T].ravel();vb=v[dy:dy+T,dx:dx+T].ravel()
                aa,bb,p=overlap_indices((0,0),(dy,dx),(T,T),(h//P,w//P));ok=v.ravel()[p];aa,bb=aa[ok],bb[ok]
                if not len(aa):continue
                q=np.linspace(0,len(aa)-1,min(128,len(aa)),dtype=int)
                per={}
                for m in modes:
                    hit=near=0
                    for X,Z,i,j,g in ((x,z,aa,bb,vb),(z,x,bb,aa,va)):
                        candidates=np.flatnonzero(g)
                        with torch.inference_mode():rank=(torch.from_numpy(X[m][i[q]]).cuda()@torch.from_numpy(Z[m][candidates]).cuda().T).argmax(1).cpu().numpy()
                        pred=candidates[rank];hit+=int((pred==j[q]).sum());near+=int((np.linalg.norm(coords[pred]-coords[j[q]],axis=1)<=1).sum())
                    per[m]={"n":2*len(q),"exact":hit/(2*len(q)),"near1":near/(2*len(q))}
                rec[f"{shift}_{orient}"]=per
        cases[id]=rec
        print(id,{m:float(np.mean([r[m]["exact"] for k,r in rec.items() if k.startswith("34_")])) for m in modes},flush=True)
    macro={}
    for sh in (34,29):
        by={id:{m:{k:float(np.mean([r[m][k] for key,r in rs.items() if key.startswith(str(sh)+"_")])) for k in ("exact","near1")} for m in modes} for id,rs in cases.items()}
        macro[str(sh)]={"per_image":by,"macro":{m:{k:float(np.mean([v[m][k] for v in by.values()])) for k in ("exact","near1")} for m in modes}}
    result={"evidence":"development only, previous train/validation, no new test","hashes":hashes,"dvt_source_blobs":BLOB,"timm":timm.__version__,
            "backbone_sha256":sha(b),"denoiser_sha256":sha(d),"field_stats":f.stats,"matched_rms":field_rms(matched),"parity":parity,
            "postprocess_times":times,"cases":cases,"summary":macro,"elapsed_s":time.perf_counter()-t0}
    with out.open("x",encoding="utf-8") as g:json.dump(result,g,indent=2,allow_nan=False)
    print("timings",times,"macro",macro,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for flag in ("aerial","prior","dev-prior","dvt-source","backbone","denoiser","output"):p.add_argument("--"+flag,required=True)
    p.add_argument("--preflight-only",action="store_true");main(p.parse_args())
