from pathlib import Path
import json,time,hashlib,math
import numpy as np
from PIL import Image
import torch
from transformers import Dinov2Model
P=Path('large');plan=json.loads((P/'plan.json').read_text());out=P/'features';out.mkdir(exist_ok=False)
torch.set_num_threads(6);torch.set_num_interop_threads(1)
model=Dinov2Model.from_pretrained('dinov2-small',local_files_only=True,use_safetensors=True).eval()
mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
tile=448;patch=14;N=32;bboxes=[]
for role in ('train','test'):
 for n in plan[role]:
  with Image.open(P/'images'/f'{n}.tif') as im,Image.open(P/'masks'/f'{n}.tif') as ma:
   assert im.size==ma.size
   w,h=im.size;geo=im.tag_v2.get(33922);scale=im.tag_v2.get(33550)
   if geo and scale:bboxes.append((n,[geo[3],geo[4]-h*scale[1],geo[3]+w*scale[0],geo[4]]))
   if role=='train':
    S=2688;x0=(w-S)//2;y0=(h-S)//2;box=(x0,y0,x0+S,y0+S)
   else:box=(0,0,(w//14)*14,(h//14)*14)
   a=np.asarray(im.crop(box).convert('RGB'));m=np.asarray(ma.crop(box));assert m.ndim==2 and np.all(np.isin(m,[0,1,2,3,4]))
  H,W=a.shape[:2];hh,ww=H//14,W//14
  mr=m.reshape(hh,14,ww,14).transpose(0,2,1,3).reshape(hh,ww,196)
  y=np.stack([(mr==c).sum(-1) for c in range(5)],axis=-1).argmax(-1).astype(np.uint8)
  del mr,m
  th,tw=math.ceil(H/tile),math.ceil(W/tile)
  # Pad only a few edge tiles. Read the valid full patch grid, not invented area.
  f=np.lib.format.open_memmap(out/f'{n}.npy',mode='w+',dtype=np.float16,shape=(hh,ww,384))
  positions=[(i,j) for i in range(th) for j in range(tw)];t=time.perf_counter()
  with torch.inference_mode():
   for k in range(0,len(positions),4):
    ps=positions[k:k+4];v=[]
    for i,j in ps:
     x=a[i*tile:min(H,(i+1)*tile),j*tile:min(W,(j+1)*tile)]
     v.append(np.pad(x,((0,tile-x.shape[0]),(0,tile-x.shape[1]),(0,0)),mode='reflect'))
    x=(torch.from_numpy(np.stack(v)).permute(0,3,1,2).float()/255-mean)/std
    z=model(pixel_values=x).last_hidden_state[:,1:];z=torch.nn.functional.normalize(z,dim=-1).reshape(-1,N,N,384).numpy().astype(np.float16)
    for (i,j),q in zip(ps,z):f[i*N:min(hh,(i+1)*N),j*N:min(ww,(j+1)*N)]=q[:min(hh-i*N,N),:min(ww-j*N,N)]
    if k%40==0:print(n,role,k+len(ps),'/',len(positions),flush=True)
  f.flush();del f;save=out/f'{n}-labels.npy';np.save(save,y,allow_pickle=False)
  r={'name':n,'role':role,'source_size':[w,h],'box':box,'feature_shape':[hh,ww,384],'counts':np.bincount(y.ravel(),minlength=5).tolist(),'encode_seconds':time.perf_counter()-t}
  (out/f'{n}.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
# Whole source footprint non-overlap, same custom projection.
for i,(a,b) in enumerate(bboxes):
 for c,d in bboxes[i+1:]:
  assert max(b[0],d[0])>=min(b[2],d[2]) or max(b[1],d[1])>=min(b[3],d[3]),(a,c)
(out/'bboxes.json').write_text(json.dumps(bboxes,indent=2));print('COMPLETE',flush=True)
