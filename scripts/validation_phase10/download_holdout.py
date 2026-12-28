from pathlib import Path
import json,hashlib,requests,tarfile,time,io
ROOT=Path(__file__).resolve().parent
plan=json.loads((ROOT/"frozen_preparation.json").read_text())
dev=json.loads((ROOT/"persist-dev.json").read_text())
assert dev["variants"]["int4"]["gate_pass"] and dev["variants"]["int8"]["gate_pass"]
# Freeze smallest passing product store before any independent PCB1 image bytes.
lock={"profile":"RawFeatureArray INT4 group64, exact row order, renormalize after reopen before unchanged Faiss FlatL2","dev_sha256":hashlib.sha256((ROOT/"persist-dev.json").read_bytes()).hexdigest(),"split_plan_sha256":hashlib.sha256((ROOT/"frozen_preparation.json").read_bytes()).hexdigest(),"holdout":"pcb1 fixed 16 reference /16 calibration/32 normal test/32 anomaly test","selection":"smallest passing product profile; same-code Zarr comparison retained; no INT8 fallback or test retuning"}
lp=ROOT/"frozen-holdout-profile.json"
if lp.exists():assert json.loads(lp.read_text())==lock
else:lp.write_text(json.dumps(lock,indent=2))
URL="https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
N=1929840640;B=8*1024*1024
s=requests.Session();total=0;calls=0;meta={}
need={}
for role,rows in plan["holdout_rows"].items():
    for r in rows:
        name=Path(r["image"]).name
        if role=="reference":dest=ROOT/"dataset-heldout"/"pcb1"/"train"/"good"/name
        elif role=="calibration":dest=ROOT/"dataset-heldout-calibration"/"pcb1"/"test"/"good"/name
        else:dest=ROOT/"dataset-heldout"/"pcb1"/"test"/("good" if r["label"]=="normal" else "bad")/name
        need[r["image"]]=dest
        if r["mask"]:need[r["mask"]]=ROOT/"dataset-heldout"/"pcb1"/"ground_truth"/"bad"/(Path(name).stem+".png")
def req(a,b):
    global total,calls
    assert 0<=a<b<=N
    for attempt in range(3):
        try:
            with s.get(URL,headers={"Range":f"bytes={a}-{b-1}"},timeout=(12,90),stream=True) as r:
                assert r.status_code==206,(r.status_code,r.headers)
                assert r.headers["Content-Range"]==f"bytes {a}-{b-1}/{N}",r.headers
                data=r.content
                assert len(data)==b-a
            total+=len(data);calls+=1;return data
        except Exception:
            if attempt==2:raise
            time.sleep(1)
def headers(buf,base):
    for off in range((-base)%512,len(buf)-511,512):
        h=buf[off:off+512]
        if h[257:262]!=b"ustar":continue
        try:
            t=tarfile.TarInfo.frombuf(h,"utf-8","strict")
            if not t.name or t.size<0:continue
            yield base+off,t
        except (tarfile.HeaderError,ValueError,UnicodeDecodeError):continue
# Probe archive directory positions only (data bytes are not decoded or used in selection).
# Category order from valid TAR records, not assumed without verification.
samples=[]
for a in range(0,N,128*1024*1024):
    b=min(a+4*1024*1024,N);buf=req(a,b)
    found=next(headers(buf,a),None)
    if found:
        off,t=found;cate=t.name.split("/")[0]
        samples.append((off,cate));print("probe",off,cate,flush=True)
# Use contiguous evidence of pcb1 and nearest prior header; if missing use entire bounded bracket
# found via category transition or targeted midpoint probes. Archive ordering must be monotone for categories.
names=[c for _,c in samples]
assert names==sorted(names),"TAR category order unexpected; do not infer range"
p=[i for i,(off,c) in enumerate(samples) if c=="pcb1"]
if p:
    lo=samples[max(0,p[0]-1)][0];hi=samples[min(len(samples)-1,p[-1]+1)][0]
elif any(c<"pcb1" for c in names) and any(c>"pcb1" for c in names):
    lo=max(off for off,c in samples if c<"pcb1");hi=min(off for off,c in samples if c>"pcb1")
else:raise RuntimeError("no bracket for pcb1")
# Narrow bracket start and end by category-aware validated headers; retain safety margin.
# Sequential parse from an actual valid TAR header across block boundaries.
offset=lo;buf=b"";base=offset
archive_limit=min(N,hi+4*1024*1024)
while offset+512<=archive_limit and need.keys()-meta.keys():
    if not (base<=offset and offset+512<=base+len(buf)):
        base=offset;buf=req(base,min(N,base+B))
    i=offset-base
    if buf[i:i+512]==bytes(512):break
    try:t=tarfile.TarInfo.frombuf(buf[i:i+512],"utf-8","strict")
    except Exception as e:raise RuntimeError(f"invalid header at {offset}") from e
    dataoff=offset+512;end=dataoff+t.size
    name=t.name.lstrip("./")
    if name in need:
        assert t.isfile();blob=buf[dataoff-base:end-base] if end<=base+len(buf) else req(dataoff,end)
        assert len(blob)==t.size
        pth=need[name];pth.parent.mkdir(parents=True,exist_ok=True);pth.write_bytes(blob)
        meta[name]={"bytes":len(blob),"sha256":hashlib.sha256(blob).hexdigest()}
        print("saved",len(meta),"/",len(need),name,flush=True)
        (ROOT/"holdout-download-partial.json").write_text(json.dumps({"entries":meta,"range_bytes":total,"requests":calls},indent=2))
    offset=dataoff+((t.size+511)//512)*512
if set(meta)!=set(need):raise RuntimeError(f"missing {len(need)-len(meta)} records, bracket {lo}-{hi}")
# Reference duplicates are copied only for the separate calibration replay.
import shutil
dst=ROOT/"dataset-heldout-calibration"/"pcb1"/"train"/"good";dst.mkdir(parents=True,exist_ok=True)
for src in (ROOT/"dataset-heldout"/"pcb1"/"train"/"good").glob("*"):shutil.copy2(src,dst/src.name)
(ROOT/"holdout-download.json").write_text(json.dumps({"source":URL,"source_size":N,"entries":meta,"range_bytes":total,"requests":calls,"profile":lock},indent=2))
print("complete",len(meta),"range bytes",total,"requests",calls,flush=True)

