"""Optional DINOv3 input adapter: local supplied weights, no downloads.

Extract aligned, native-scale patch tiles into a VisualDebias manifest. This
excludes incomplete patch rows/columns explicitly in the boolean valid mask.
"""
import argparse,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np
from visual_debias.calibration_geometry import GridScene,plan_grid

KNOWN={"small":"08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d",
       "base":"73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"}

def origins(n,tile,stride):
    if not 0<stride<=tile<=n:raise ValueError("Invalid tile length or stride")
    return sorted(set(range(0,n-tile+1,stride))|{n-tile})

def main(args):
    from PIL import Image
    out=Path(args.output)
    if args.tile%16 or args.stride%16 or args.tile<32 or args.stride<16 or args.stride>args.tile:
        raise ValueError("Use positive tile/stride multiples of 16, stride<=tile")
    if args.plan_only:
        tile=args.tile//16;stride=args.stride//16
        def grids():
            for i,path in enumerate(args.images):
                with Image.open(path) as im:W,H=im.size
                h=max(tile,(H+15)//16);w=max(tile,(W+15)//16)
                valid=np.zeros((h,w),bool);valid[:H//16,:W//16]=True
                yield GridScene(f"input-{i}",(h,w),tuple(itertools.product(origins(h,tile,stride),origins(w,tile,stride))),valid)
        report=plan_grid((tile,tile),grids())
        with out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)
        print(out)
        return
    if not all((args.weights,args.dinov3_repo,args.source_revision)):
        raise ValueError("Provide weights, official DINOv3 checkout and pinned source revision for feature extraction")
    import torch
    weights=Path(args.weights);sha=hashlib.sha256(weights.read_bytes()).hexdigest()
    if sha!=KNOWN[args.backbone]:raise ValueError("Checkpoint does not match supported official LVD1689M SHA256")
    if not args.source_revision.strip():raise ValueError("Provide pinned DINOv3 source revision identifier")
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16,dinov3_vitb16
    model=(dinov3_vits16 if args.backbone=="small" else dinov3_vitb16)(pretrained=False)
    model.load_state_dict(torch.load(str(weights),weights_only=True,map_location="cpu"),strict=True)
    device=args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model=model.to(device).eval()
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    tile=args.tile//16;stride=args.stride//16;enc=f"dinov3:{args.backbone}:{sha}:{args.source_revision}:RGB-imagenet:patch16:tile{args.tile}"
    out.mkdir(exist_ok=False)
    scenes=[]
    for i,path in enumerate(args.images):
        p=Path(path)
        with Image.open(p) as im:
            im=im.convert("RGB");rgb=np.asarray(im).copy()
        H,W=rgb.shape[:2];h=max(tile,(H+15)//16);w=max(tile,(W+15)//16)
        canvas=np.zeros((h*16,w*16,3),np.uint8);canvas[:H,:W]=rgb
        valid=np.zeros((h,w),bool);valid[:H//16,:W//16]=True
        sceneid=f"{p.stem}-{hashlib.sha256(p.read_bytes()).hexdigest()[:12]}"
        if any(s["id"]==sceneid for s in scenes):raise ValueError("Duplicate input image")
        maskname=f"s{i}_valid.npy"
        with (out/maskname).open("xb") as f:np.save(f,valid,allow_pickle=False)
        ts=[]
        for j,(y,x) in enumerate(itertools.product(origins(h,tile,stride),origins(w,tile,stride))):
            patch=canvas[y*16:(y+tile)*16,x*16:(x+tile)*16].copy()
            rgbt=torch.from_numpy(patch).permute(2,0,1)[None].to(device=device,dtype=torch.float32)/255.
            with torch.inference_mode():feat=model.get_intermediate_layers((rgbt-mean)/std,n=1,reshape=True)[0]
            assert feat.shape[-2:]==(tile,tile)
            feat=feat[0].permute(1,2,0).float().cpu().numpy();name=f"s{i}_tile{j}.npy"
            with (out/name).open("xb") as f:np.save(f,feat,allow_pickle=False)
            ts.append({"origin":[y,x],"features":name})
        scenes.append({"id":sceneid,"canvas_shape":[h,w],"original_pixels":[H,W],"valid":maskname,"tiles":ts})
    with (out/"manifest.json").open("x",encoding="utf-8") as f:json.dump({"encoder_id":enc,"tile_shape":[tile,tile],"scenes":scenes},f,indent=2)
    print(out/"manifest.json")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",nargs="+",required=True);p.add_argument("--output",required=True)
    p.add_argument("--weights");p.add_argument("--dinov3-repo");p.add_argument("--source-revision");p.add_argument("--plan-only",action="store_true",help="Compute geometry report from image dimensions only; output is a new JSON file, no model/weights required")
    p.add_argument("--backbone",choices=("small","base"),default="base");p.add_argument("--tile",type=int,default=768)
    p.add_argument("--stride",type=int,default=384);p.add_argument("--device",choices=("cpu","cuda"))
    main(p.parse_args())
