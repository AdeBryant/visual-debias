"""Select 2 trainval + 2 test images per official breed, before reading images/masks."""
import tarfile,hashlib,json
from pathlib import Path
from collections import defaultdict
P=Path('pets')
def sha(b):return hashlib.sha256(b).hexdigest()
with tarfile.open(P/'annotations.tar.gz','r:gz') as z:
 def lookup(n):
  return next(m for m in z.getmembers() if m.name.lstrip('./')==n)
 def keys(n):
  out=defaultdict(list)
  for line in z.extractfile(lookup('annotations/'+n+'.txt')).read().decode().splitlines():
   if line.startswith('#') or not line.strip():continue
   s,c,*rest=line.split()
   out[int(c)].append(s)
  return out
 a,b=keys('trainval'),keys('test')
 assert set(a)==set(b)==set(range(1,38))
 select={}
 for role,split in [('train',a),('test',b)]:
  select[role]=[dict(name=s,breed=k) for k,values in sorted(split.items()) for s in sorted(values,key=lambda s:sha(('20261227:'+s).encode()))[:2]]
 assert len(select['train'])==len(select['test'])==74 and not {i['name'] for i in select['train']}&{i['name'] for i in select['test']}
 plan={'source':'Oxford-IIIT Pet official CC BY-SA 4.0', 'selection':'official trainval/test per breed, fixed SHA256(20261227:name), first two, frozen before image/mask access','models':{'dinov2':'facebook/dinov2-small@8c0210022ead0e9012784aecff426ff6613bf835','clip':'openai/clip-vit-base-patch32@4cc56155249b33c56cf4c00db1cb66c4462cd17a'},'preprocessing':'448x448 bicubic RGB; nearest mask; final patch tokens L2 normalized FP16; patch label foreground if >50% label1, background if >50% label2, else ignore; binary task','classifier':'one fixed LogisticRegression training-only, 128 per class per image max, seed20261227','codec_profiles':'quarter rank=C/4 and half C/2, fixed independent train-only 256 samples/map (or all if fewer); 256 centroids, eight Lloyd steps, block DINO16, CLIP8; global PCA-PQ Faiss 2D groups, same sampled train features and same rank; actual shared dictionary bytes','metrics':'macro foreground IoU, binary mIoU and FP16 prediction agreement, per-image bootstrap CI difference; 2 partner-breed queries/image (one each foreground/background where available), original-neighbor R10 and semantic P10 and exact same-code Top10; report rate/quality both profiles, no tuning','selected':select}
 with (P/'plan.json').open('x') as f:json.dump(plan,f,indent=2)
 print('frozen plan',sha((P/'plan.json').read_bytes()),flush=True)
 want={i['name'] for v in select.values() for i in v}
 (P/'selected-masks').mkdir(exist_ok=True)
 for n in sorted(want):
  data=z.extractfile(lookup('annotations/trimaps/'+n+'.png')).read()
  (P/'selected-masks'/f'{n}.png').write_bytes(data)
(P/'selected-images').mkdir(exist_ok=True)
with tarfile.open(P/'images.tar.gz','r|gz') as z:
 found=set()
 for m in z:
  if m.isfile() and Path(m.name).suffix.lower()=='.jpg' and Path(m.name).stem in want:
   n=Path(m.name).stem
   (P/'selected-images'/f'{n}.jpg').write_bytes(z.extractfile(m).read())
   found.add(n)
 assert found==want,(len(found),len(want))
records=[]
for role,rs in select.items():
 for r in rs:
  n=r['name'];rec={**r,'role':role,'image_sha256':sha((P/'selected-images'/f'{n}.jpg').read_bytes()),'mask_sha256':sha((P/'selected-masks'/f'{n}.png').read_bytes())}
  records.append(rec)
(P/'manifest.json').write_text(json.dumps(records,indent=2))
print('selected',len(records),'manifest',sha((P/'manifest.json').read_bytes()),flush=True)
