"""Reproduce the DINOv2 integration pilot with authorized local RGB/mask TIFFs.

No automatic downloads. Requires PyTorch, Transformers, NumPy and Pillow.
Weights should be a locally supplied official DINOv2-S safetensors directory.
The output is a normalized HWC FP16 token map and HW token-majority labels.
"""
import argparse
from pathlib import Path
import time,json,hashlib
import numpy as np
from PIL import Image


def main(argv=None):
    import torch
    from transformers import Dinov2Model
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image",required=True,type=Path);p.add_argument("--mask",required=True,type=Path)
    p.add_argument("--weights",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--crop",type=int,default=2688);p.add_argument("--threads",type=int,default=6)
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args(argv)
    if args.crop<=0 or args.crop%224 or min(args.threads,args.batch)<=0:p.error("positive crop (multiple of 224), threads, batch required")
    for q in (args.output,args.output.with_name(args.output.stem+"-labels.npy"),args.output.with_suffix(".json")):
        if q.exists():raise FileExistsError(q)
    if args.output.suffix!=".npy":p.error("--output must be an .npy file")
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    model=Dinov2Model.from_pretrained(args.weights,local_files_only=True,use_safetensors=True).eval()
    if model.config.patch_size!=14 or model.config.hidden_size!=384:raise ValueError("expected DINOv2-S patch14/384")
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
    S=args.crop;tile=224;patch=14;T=S//tile;N=S//patch
    with Image.open(args.image) as image,Image.open(args.mask) as mask:
        if image.size!=mask.size or min(image.size)<S:raise ValueError("source/mask sizes incompatible")
        w,h=image.size;x0=(w-S)//2;y0=(h-S)//2;box=(x0,y0,x0+S,y0+S)
        a=np.asarray(image.crop(box).convert("RGB"));m=np.asarray(mask.crop(box))
    if m.ndim!=2 or not np.all(np.isin(m,[0,1,2,3,4])):raise ValueError("expected indexed LandCover.ai labels 0–4")
    rows=m.reshape(N,patch,N,patch).transpose(0,2,1,3).reshape(N,N,patch*patch)
    label=np.stack([(rows==c).sum(-1) for c in range(5)],axis=-1).argmax(-1).astype(np.uint8)
    coords=[(y,x) for y in range(T) for x in range(T)]
    f=np.empty((N,N,384),np.float16);start=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(coords),args.batch):
            positions=coords[i:i+args.batch]
            arr=np.stack([a[y*tile:(y+1)*tile,x*tile:(x+1)*tile] for y,x in positions])
            x=(torch.from_numpy(arr).permute(0,3,1,2).float()/255-mean)/std
            z=model(pixel_values=x).last_hidden_state[:,1:]
            z=torch.nn.functional.normalize(z,dim=-1).reshape(-1,tile//patch,tile//patch,384).numpy().astype(np.float16)
            for (yy,xx),v in zip(positions,z):
                f[yy*(tile//patch):(yy+1)*(tile//patch),xx*(tile//patch):(xx+1)*(tile//patch)]=v
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("xb") as o:np.save(o,f,allow_pickle=False)
    with args.output.with_name(args.output.stem+"-labels.npy").open("xb") as o:np.save(o,label,allow_pickle=False)
    r={"source_size":[w,h],"crop":box,"shape":list(f.shape),"seconds":time.perf_counter()-start,
       "class_counts":np.bincount(label.ravel(),minlength=5).tolist(),
       "feature_sha256":hashlib.sha256(args.output.read_bytes()).hexdigest()}
    with args.output.with_suffix(".json").open("x",encoding="utf-8") as o:json.dump(r,o,indent=2)
    print(json.dumps(r))
    return 0

if __name__=="__main__":raise SystemExit(main())
