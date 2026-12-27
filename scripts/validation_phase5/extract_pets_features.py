"""Frozen Oxford-IIIT Pet pilot: extract two different model families."""
from pathlib import Path
import json,time,hashlib,argparse
import numpy as np
from PIL import Image
import torch
from transformers import Dinov2Model,CLIPVisionModel
p=argparse.ArgumentParser();p.add_argument('--model',choices=['dinov2','clip'],required=True);a=p.parse_args()
P=Path('pets');plan=json.loads((P/'plan.json').read_text());out=P/('features-'+a.model);out.mkdir(exist_ok=False)
torch.set_num_threads(6);torch.set_num_interop_threads(1)
if a.model=='dinov2':
 model=Dinov2Model.from_pretrained('dinov2',local_files_only=True,use_safetensors=True).eval()
 mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
 patch=14;channels=384
else:
 model=CLIPVisionModel.from_pretrained('clip',local_files_only=True,use_safetensors=True).eval()
 mean=torch.tensor([.48145466,.4578275,.40821073])[None,:,None,None];std=torch.tensor([.26862954,.26130258,.27577711])[None,:,None,None]
 patch=32;channels=768
S=448;N=S//patch
r=[{**x,'role':role} for role in ('train','test') for x in plan['selected'][role]]
meta=[];t=time.perf_counter()
with torch.inference_mode():
 for k in range(0,len(r),4):
  batch=r[k:k+4];raw=[];labels=[]
  for item in batch:
   n=item['name']
   with Image.open(P/'selected-images'/f'{n}.jpg') as im:
    rgb=np.asarray(im.convert('RGB').resize((S,S),Image.Resampling.BICUBIC))
   with Image.open(P/'selected-masks'/f'{n}.png') as ma:
    m=np.asarray(ma.resize((S,S),Image.Resampling.NEAREST))
   assert m.ndim==2 and np.all(np.isin(m,[1,2,3])),(n,m.shape,np.unique(m))
   q=m.reshape(N,patch,N,patch).transpose(0,2,1,3).reshape(N,N,patch*patch)
   y=np.full((N,N),-1,np.int8);y[(q==1).sum(-1)>patch*patch/2]=1;y[(q==2).sum(-1)>patch*patch/2]=0
   raw.append(rgb);labels.append(y)
  x=(torch.from_numpy(np.stack(raw)).permute(0,3,1,2).float()/255-mean)/std
  z=model(pixel_values=x,**({'interpolate_pos_encoding':True} if a.model=='clip' else {})).last_hidden_state[:,1:]
  assert z.shape==(len(batch),N*N,channels),z.shape
  z=torch.nn.functional.normalize(z,dim=-1).reshape(-1,N,N,channels).numpy().astype(np.float16)
  for item,f,y in zip(batch,z,labels):
   n=item['name'];np.save(out/f'{n}.npy',f,allow_pickle=False);np.save(out/f'{n}-labels.npy',y,allow_pickle=False)
   meta.append({**item,'shape':list(f.shape),'ignore':int((y<0).sum()),'foreground':int((y==1).sum()),'background':int((y==0).sum()),'feature_sha256':hashlib.sha256((out/f'{n}.npy').read_bytes()).hexdigest()})
  if k%20==0:print(a.model,k+len(batch),'/',len(r),flush=True)
(out/'manifest.json').write_text(json.dumps({'model':a.model,'seconds':time.perf_counter()-t,'items':meta},indent=2))
print('COMPLETE',a.model,len(r),time.perf_counter()-t,flush=True)
