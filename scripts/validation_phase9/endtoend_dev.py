from pathlib import Path
import sys, json, time, hashlib, struct, threading, http.client, math
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
import numcodecs, zarr
ROOT=Path(__file__).resolve().parent
P8=ROOT.parent/"phase8-fidelity-v1"; OLD=ROOT.parent/"phase7-microsam-v1"
sys.path.insert(0,str(P8/"package"))
from visual_debias.raw_feature import RawFeatureArray
native=OLD/"slideflow-pilot-level0"/"native"
def get(name):
    p=native/name
    return [np.load(p/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in ["grid","valid","label"]]
def normalized(x):
    x=np.asarray(x,dtype=np.float64); norms=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norms,out=np.zeros_like(x),where=norms>0)
def top(s,k=10,ids=None):
    ids=np.arange(len(s)) if ids is None else ids
    return ids[np.lexsort((ids,-s))[:k]]
def score(rows,ids,q):return (rows.astype(np.float64)@q)*inv[ids]
raw=np.memmap(ROOT/"original-dev-fp32.bin",dtype="<f4",mode="r").reshape(-1,2048)
n,d=raw.shape; rb=d*4; ids=np.arange(n)
x,v,l=get("tumor_084"); tx,tv,tl=get("tumor_091")
assert np.array_equal(raw,x[v])
rng=np.random.default_rng(20261228);q=[]
for k in (0,1):
    a=np.argwhere(tv & (tl==k));rng.shuffle(a);q.extend(tx[i,j] for i,j in a[:16])
q=normalized(q)
t=time.perf_counter()
with RawFeatureArray(P8/"production-wsi"/"tumor_084") as f:
    rec=normalized(f[:][v])
index_open_ms=(time.perf_counter()-t)*1000
truth=normalized(raw)
inv=np.divide(1,np.linalg.norm(raw.astype(np.float64),axis=1),out=np.zeros(n,np.float64),where=np.linalg.norm(raw.astype(np.float64),axis=1)>0)
rad=np.nextafter(np.linalg.norm(truth-rec,axis=1).astype(np.float32),np.float32(np.inf)).astype(np.float64)+1e-12
ref=[top(score(raw,ids,a)) for a in q]
assert all(np.array_equal(ref[i],top(truth@a)) for i,a in enumerate(q))
index_path=P8/"production-wsi"/"tumor_084"
index_bytes=sum(p.stat().st_size for p in index_path.rglob("*") if p.is_file())+4*n
# Real exact local baseline: mmap with precomputed norms; also lossless Zarr sparse row stores.
codec=numcodecs.Zstd(level=3)
paths={"raw":ROOT/"original-dev-fp32.bin"}
slices={"raw":np.arange(n+1,dtype=np.int64)*rb}
groups={"raw":1}
build={}
for g in (1,4,16,64):
    p=ROOT/f"lossless-zstd-{g}.bin"; off=[0];t=time.perf_counter()
    with p.open("wb") as f:
        for a in range(0,n,g):
            data=codec.encode(np.ascontiguousarray(raw[a:a+g])); f.write(data);off.append(off[-1]+len(data))
    name=f"zstd{g}";paths[name]=p;slices[name]=np.array(off,dtype=np.int64);groups[name]=g
    build[name]=(time.perf_counter()-t)*1000
# Actual Zarr format v2 (sparse compact row bank, Zstd) baseline on same FP32 precision.
zp=ROOT/"exact-fp32-rows.zarr"
z=zarr.open_array(str(zp),mode="w",shape=raw.shape,chunks=(64,d),dtype="float32",zarr_format=2,compressor=codec)
z[:]=raw
assert np.array_equal(z[:],raw)
zbytes=sum(p.stat().st_size for p in zp.rglob("*") if p.is_file())
def decode(name,start,stop,data):
    g=groups[name];offs=slices[name]
    if name=="raw":return np.frombuffer(data,dtype="<f4").reshape(-1,d)
    chunks=[]
    for j in range(start,stop):
        ba=int(offs[j]-offs[start]);bb=int(offs[j+1]-offs[start])
        chunks.append(np.frombuffer(codec.decode(data[ba:bb]),dtype="<f4").reshape(-1,d))
    return np.concatenate(chunks,axis=0)
def plan(name,rows,bridge):
    pages=np.unique(rows//groups[name]);off=slices[name]
    if len(pages)==0:return []
    out=[];a=b=int(pages[0])
    for p in pages[1:]:
        p=int(p)
        if int(off[p]-off[b+1]) <= bridge:b=p
        else:out.append((a,b+1));a=b=p
    out.append((a,b+1));return out
class Server(HTTPServer):
    allow_reuse_address=True
    latency=0.;bw=1e9
    def get_request(self):
        c,a=super().get_request()
        import socket
        c.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        return c,a
class Handler(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def log_message(self,*args):pass
    def do_GET(self):
        name=self.path[1:];p=paths[name];size=p.stat().st_size
        h=self.headers.get("Range")
        if h:
            a,b=map(int,h[6:].split("-"));status=206
        else:a,b,status=0,size-1,200
        if not (0<=a<=b<size):self.send_error(416);return
        with p.open("rb",buffering=0) as f:
            f.seek(a);buf=f.read(b-a+1)
        # Controlled per-request delay and transfer rate on actual loopback HTTP (not production network).
        time.sleep(self.server.latency+len(buf)/self.server.bw)
        self.send_response(status);self.send_header("Content-Length",len(buf))
        if status==206:self.send_header("Content-Range",f"bytes {a}-{b}/{size}")
        self.end_headers();self.wfile.write(buf)
srv=Server(("127.0.0.1",0),Handler)
thr=threading.Thread(target=srv.serve_forever,daemon=True);thr.start()
class Reader:
    def __init__(self,name,remote):
        self.name=name;self.remote=remote;self.bytes=self.requests=0
        self.c=http.client.HTTPConnection("127.0.0.1",srv.server_port,timeout=20) if remote else None
        self.f=None if remote else paths[name].open("rb",buffering=0)
    def ranges(self,ps):
        off=slices[self.name];g=groups[self.name];out=[]
        for a,b in ps:
            s,e=int(off[a]),int(off[b])
            if self.remote:
                self.c.request("GET","/"+self.name,headers={"Range":f"bytes={s}-{e-1}"})
                r=self.c.getresponse();buf=r.read();assert r.status==206
            else:self.f.seek(s);buf=self.f.read(e-s)
            assert len(buf)==e-s;self.bytes+=len(buf);self.requests+=1
            out.append((a*g,decode(self.name,a,b,buf)))
        return out
    def pick(self,rows,bridge):
        rows=np.asarray(rows,dtype=np.int64)
        out=np.empty((len(rows),d),dtype=np.float32)
        for a,z in self.ranges(plan(self.name,rows,bridge)):
            mask=(rows>=a)&(rows<a+len(z));out[mask]=z[rows[mask]-a]
        return out
    def full(self):
        return self.ranges([(0,len(slices[self.name])-1)])[0][1]
    def close(self):
        if self.c:self.c.close()
        if self.f:self.f.close()
def measure(name,method,a,k=10,remote=True):
    rd=Reader(name,remote);t=time.perf_counter()
    if method=="full":
        out=top(score(rd.full(),ids,a),k)
    else:
        s=rec@a; upper=s+rad;lower=s-rad; seed=top(s,k)
        bridge=int(srv.latency*srv.bw) if remote else 0
        if method=="approx20":
            cand=np.sort(top(s,20))
            out=top(score(rd.pick(cand,bridge),cand,a),k,cand)
        elif method=="one":
            th=np.partition(lower,-k)[-k];cand=np.flatnonzero(upper>=th-1e-12)
            out=top(score(rd.pick(cand,bridge),cand,a),k,cand)
        elif method=="two":
            tscore=score(rd.pick(seed,bridge),seed,a);th=min(tscore)
            cand=np.flatnonzero(upper>=th-1e-12)
            # Use cached seed scores; avoid requesting those rows twice when possible.
            rem=np.setdiff1d(cand,seed);sc=score(rd.pick(rem,bridge),rem,a)
            allid=np.concatenate((seed,rem));sall=np.concatenate((tscore,sc))
            out=top(sall,k,allid)
        elif method=="adaptive":
            th=np.partition(lower,-k)[-k];c1=np.flatnonzero(upper>=th-1e-12);p=plan(name,c1,bridge)
            cost=lambda pp:sum((int(slices[name][b]-slices[name][aa])/srv.bw+srv.latency) for aa,b in pp)
            fullcost=cost([(0,len(slices[name])-1)])
            # A smaller number of requests can favor one-wave over two-wave.
            if cost(p)>=fullcost:
                out=top(score(rd.full(),ids,a),k)
            else:
                out=top(score(rd.pick(c1,bridge),c1,a),k,c1)
        else:raise ValueError(method)
    ms=(time.perf_counter()-t)*1000
    rd.close()
    return out,ms,rd.bytes,rd.requests
def stat(a):
    return {"mean":float(np.mean(a)),"p50":float(np.median(a)),"p95":float(np.percentile(a,95))}
def collect(run):
    rows=[]
    for i,a in enumerate(q):
        o,t,b,r=run(a); rows.append((np.array_equal(o,ref[i]),t,b,r,len(set(o)&set(ref[i]))/10))
    return {"exact":sum(int(x[0]) for x in rows),"ms":stat([x[1] for x in rows]),"bytes":stat([x[2] for x in rows]),"requests":stat([x[3] for x in rows]),"recall":float(np.mean([x[4] for x in rows]))}
result={"n":n,"dim":d,"queries":len(q),"index_open_ms":index_open_ms,"index_bytes":index_bytes,"inverse_norm_bytes":inv.nbytes,"index_resident_float64_bytes":rec.nbytes+rad.nbytes,"archive_bytes":{k:paths[k].stat().st_size+ (0 if k=="raw" else slices[k].nbytes) for k in paths},"zarr_bytes":zbytes,"build_ms":build,"local":{},"http":{}}
try:
    def localmm(a):
        t=time.perf_counter();o=top(score(raw,ids,a));return o,(time.perf_counter()-t)*1000,raw.nbytes,1
    def localz(a):
        t=time.perf_counter();o=top(score(z[:],ids,a));return o,(time.perf_counter()-t)*1000,zbytes,math.ceil(n/64)
    result["local"]["fp32_mmap"]=collect(localmm)
    result["local"]["zarr_fp32_zstd"]=collect(localz)
    for name in ("raw","zstd4","zstd16"):
        for m in ("full","one","two","approx20"):
            result["local"][name+"_"+m]=collect(lambda a:measure(name,m,a,remote=False))
    print("LOCAL DONE",flush=True)
    for lat,bw in ((0.00025,200e6),(.002,50e6)):
        srv.latency=lat;srv.bw=bw
        key=f"{lat*1000}ms-{bw/1e6}MBps"
        result["http"][key]={}
        for name in ("raw","zstd4","zstd16","zstd64"):
            for m in ("full","one","two","adaptive","approx20"):
                result["http"][key][name+"_"+m]=collect(lambda a:measure(name,m,a,remote=True))
                print(key,name,m,result["http"][key][name+"_"+m]["ms"]["p95"],flush=True)
                (ROOT/"endtoend-dev-partial.json").write_text(json.dumps(result,indent=2))
    (ROOT/"endtoend-dev.json").write_text(json.dumps(result,indent=2))
finally:srv.shutdown();srv.server_close()

