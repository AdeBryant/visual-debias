import urllib.request,io,zipfile,hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path('large');P.mkdir(exist_ok=True)
URL='https://landcover.ai.linuxpolska.com/download/landcover.ai.v1.zip'
plan={'source':URL,'train':['N-33-119-C-c-3-3','N-33-96-D-d-1-1','N-34-66-C-c-4-3','M-33-32-B-b-4-4'],'test':['M-34-56-A-b-1-4','M-34-6-A-d-2-2','N-33-139-D-c-1-3'],'why':'four original phase3 train-only sources (not previous test) rather than phase4 crops lacking class1. Three new test sheet prefixes for collection access validation, fixed before access. Train centered2688px; test full native complete patch extent, reflect pad to tile448 then discard padded tokens. No content-based replacements. Same DINOv2-S 448 tiles patch14 normalized FP16. Fixed rank96 B16,256 PQ centroids,8iter,3000 samples/map; same-code adaptive and collection query; profiles separate from test labels; no test tuning.'}
(P/'plan.json').write_text(json.dumps(plan,indent=2));print('frozen',hashlib.sha256((P/'plan.json').read_bytes()).hexdigest(),flush=True)
class RangeFile(io.RawIOBase):
 def __init__(self):
  self.pos=0
  with urllib.request.urlopen(urllib.request.Request(URL,headers={'Range':'bytes=0-0'}),timeout=30) as r:
   assert r.status==206;self.size=int(r.headers['Content-Range'].split('/')[-1])
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,o,w=0):
  self.pos=o if w==0 else self.pos+o if w==1 else self.size+o
  return self.pos
 def read(self,n=-1):
  n=self.size-self.pos if n<0 else min(n,self.size-self.pos)
  if n<=0:return b''
  assert n<200*1024*1024
  first=self.pos;last=first+n-1
  with urllib.request.urlopen(urllib.request.Request(URL,headers={'Range':f'bytes={first}-{last}'}),timeout=100) as r:
   assert r.status==206 and r.headers['Content-Range']==f'bytes {first}-{last}/{self.size}'
   b=r.read(n+1);assert len(b)==n
  self.pos+=n;return b
def get(n):
 f=RangeFile();out=[]
 with zipfile.ZipFile(f) as z:
  for kind in ('images','masks'):
   rel=f'{kind}/{n}.tif';d=P/rel;d.parent.mkdir(exist_ok=True)
   if not d.exists():
    b=z.read(rel);d.write_bytes(b)
   h=hashlib.sha256(d.read_bytes()).hexdigest();out.append({'path':rel,'bytes':d.stat().st_size,'sha256':h})
   print(rel,d.stat().st_size,h,flush=True)
 return out
with ThreadPoolExecutor(3) as e:rec=list(e.map(get,plan['train']+plan['test']))
(P/'manifest.json').write_text(json.dumps(sum(rec,[]),indent=2))
print('DONE',flush=True)
