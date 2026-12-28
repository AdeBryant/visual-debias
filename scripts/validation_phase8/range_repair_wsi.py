"""Resume bounded official S3 WSI download via verified disjoint byte ranges."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,hashlib,requests,time,os
ROOT=Path(os.environ["VISUAL_DEBIAS_PHASE8_ROOT"]).resolve();DEST=ROOT/"slide-repair-data"
BASE="https://camelyon-dataset.s3.us-west-2.amazonaws.com/"
chosen=json.loads((DEST/"selection.json").read_text())["chosen"]
CHUNK=8<<20
def run(row):
 name=row["name"];dst=DEST/(name+".tif");tmp=DEST/(name+".ranges.part");progress=DEST/(name+".ranges.json")
 if dst.exists():
  with dst.open("rb") as f:assert hashlib.file_digest(f,"md5").hexdigest()==row["md5"]
  return
 n=row["bytes"];segments=[(i,min(i+CHUNK,n)-1) for i in range(0,n,CHUNK)]
 if not tmp.exists():
  with tmp.open("wb") as f:f.truncate(n)
  completed=set()
 else:
  assert tmp.stat().st_size==n
  completed=set(json.loads(progress.read_text())["completed"]) if progress.exists() else set()
 def block(segment):
  a,b=segment
  for retry in range(4):
   try:
    response=requests.get(BASE+row["key"],headers={"Range":f"bytes={a}-{b}"},timeout=(15,35))
    assert response.status_code==206 and response.headers.get("Content-Range")==f"bytes {a}-{b}/{n}" and len(response.content)==b-a+1
    with tmp.open("r+b") as f:f.seek(a);f.write(response.content);f.flush()
    return a
   except Exception as e:
    print("retry",name,a,retry,type(e).__name__,flush=True);time.sleep(2**retry)
  raise RuntimeError(f"range failed {name} {a}")
 with ThreadPoolExecutor(max_workers=8) as ex:
  fs=[ex.submit(block,s) for s in segments if s[0] not in completed]
  for f in as_completed(fs):
   completed.add(f.result())
   ptmp=progress.with_suffix(".json.tmp");ptmp.write_text(json.dumps({"completed":sorted(completed),"size":n,"chunk":CHUNK}),encoding="utf-8");os.replace(ptmp,progress)
   if len(completed)%8==0 or len(completed)==len(segments):print(name,len(completed),"/",len(segments),flush=True)
 assert len(completed)==len(segments)
 with tmp.open("rb") as f:actual=hashlib.file_digest(f,"md5").hexdigest()
 if actual!=row["md5"]:raise RuntimeError(f"whole-file MD5 mismatch {name} {actual}")
 tmp.rename(dst);print("verified",name,n,actual,flush=True)
for row in chosen:run(row)


