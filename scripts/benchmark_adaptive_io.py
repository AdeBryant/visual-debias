"""Adaptive exact-query comparison over real local bytes and loopback HTTP Range.
Controlled delays and rate pacing are explicitly emulation, not S3 benchmarks.
The suffix is served only from an already verified local file on 127.0.0.1.
"""
from __future__ import annotations
import argparse,json,time,threading,http.client,socket,re,tempfile
from dataclasses import replace
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import numpy as np
from visual_debias import SpatialPQIndex,IOProfile,AdaptiveSearcher


class _RangeServer:
    def __init__(self,path,probe,delay,bandwidth):
        paths={"/suffix":Path(path),"/probe":Path(probe)}
        class Handler(BaseHTTPRequestHandler):
            protocol_version="HTTP/1.1"
            def setup(self):
                super().setup();self.connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            def log_message(self,*args):pass
            def do_GET(self):
                f=paths.get(self.path);m=re.fullmatch(r"bytes=(\d+)-(\d+)",self.headers.get("Range",""))
                if f is None or m is None:self.send_error(404);return
                a,b=map(int,m.groups());size=f.stat().st_size
                if not 0<=a<=b<size:self.send_error(416);return
                n=b-a+1;time.sleep(delay+n/bandwidth) # controlled emulation
                with f.open("rb") as fd:fd.seek(a);v=fd.read(n)
                self.send_response(206);self.send_header("Content-Range",f"bytes {a}-{b}/{size}")
                self.send_header("Content-Length",str(n));self.end_headers();self.wfile.write(v)
        self.s=ThreadingHTTPServer(("127.0.0.1",0),Handler);self.t=threading.Thread(target=self.s.serve_forever,daemon=True)
        self.t.start();self.conn=http.client.HTTPConnection("127.0.0.1",self.s.server_port,timeout=30)
    def read(self,path,offset,n,total):
        self.conn.request("GET",path,headers={"Range":f"bytes={offset}-{offset+n-1}"})
        r=self.conn.getresponse();v=r.read()
        if r.status!=206 or r.getheader("Content-Range")!=f"bytes {offset}-{offset+n-1}/{total}" or len(v)!=n:
            raise IOError("range response mismatch")
        return v
    def close(self):self.conn.close();self.s.shutdown();self.s.server_close();self.t.join()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def calibrate(read_at,size):
    # Dedicated unrelated probe object, two request sizes, robust medians.
    small=4096;large=min(1024*1024,size)
    if large<=small:raise ValueError("probe too small")
    def run(n):
        ts=[]
        for j in range(9):
            at=(j*64193)%(size-n+1);t=time.perf_counter();v=read_at(at,n)
            if len(v)!=n:raise IOError("bad probe")
            ts.append(time.perf_counter()-t)
        return float(np.median(ts))
    t0=run(small);t1=run(large)
    slope=max((t1-t0)/(large-small),1e-10)
    return IOProfile(max(0,t0-small*slope),1/slope),{"small_seconds":t0,"large_seconds":t1,"probe_bytes":size}


def run(idx,qs,profile,cb,label):
    engine=AdaptiveSearcher(idx,profile,read_at=cb);rows=[];checks=0;disagreements=0
    for j,q in enumerate(qs):
        ref=idx.search(q,mode="full")
        for mode in ["full","certified","adaptive"][j%3:]+["full","certified","adaptive"][:j%3]:
            t=time.perf_counter();r=engine.search(q,mode=mode);wall=time.perf_counter()-t
            checks+=1
            fail=not np.array_equal(r.coordinates,ref.coordinates) or not np.allclose(r.scores,ref.scores,atol=1e-12,rtol=0)
            disagreements+=int(fail)
            rows.append({"query":j,"mode":mode,"wall_ms":wall*1000,"bytes":r.read_bytes,"requests":r.range_requests,
                         "route":r.route,"estimated_io_ms":r.predicted_io_seconds*1000,"candidate_count":r.candidate_count,"disagree":bool(fail)})
    summary={}
    for m in ("full","certified","adaptive"):
        v=[x for x in rows if x["mode"]==m]
        summary[m]={"median_ms":float(np.median([x["wall_ms"] for x in v])),
                    "mean_ms":float(np.mean([x["wall_ms"] for x in v])),
                    "p95_ms":float(np.percentile([x["wall_ms"] for x in v],95)),
                    "mean_bytes":float(np.mean([x["bytes"] for x in v])),
                    "mean_requests":float(np.mean([x["requests"] for x in v]))}
    oracle=[];rat=[]
    for j in range(len(qs)):
        v={x["mode"]:x["wall_ms"] for x in rows if x["query"]==j}
        best=min(v["full"],v["certified"]);oracle.append(best);rat.append(v["adaptive"]/best)
    return {"condition":label,"profile":profile.__dict__,"checks":checks,"disagreements":disagreements,
            "median_adaptive_over_fastest_fixed":float(np.median(rat)),"mean_fastest_fixed_ms":float(np.mean(oracle)),
            "summary":summary,"rows":rows}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",required=True,type=Path);p.add_argument("--queries",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path);p.add_argument("--delays-ms",type=float,nargs="*",default=[.5,2.,5.])
    p.add_argument("--bandwidth-mb-s",type=float,default=100.)
    p.add_argument("--max-request-mib",type=int,default=8)
    a=p.parse_args(argv)
    if a.output.exists():raise FileExistsError(a.output)
    if a.bandwidth_mb_s<=0 or a.max_request_mib<1 or any(d<0 for d in a.delays_ms):p.error("invalid delay/bandwidth")
    qs=np.load(a.queries,allow_pickle=False)
    if qs.ndim!=2 or not len(qs):p.error("queries must be nonempty N×C")
    res=[]
    with SpatialPQIndex.open(a.index) as idx,tempfile.TemporaryDirectory() as td:
        probe=Path(td)/"probe.bin";probe.write_bytes(np.random.default_rng(1).bytes(2*1024*1024))
        with probe.open("rb",buffering=0) as f:
            def local(pos,n):f.seek(pos);return f.read(n)
            profile,cal=calibrate(local,probe.stat().st_size)
        profile=replace(profile,max_request_bytes=a.max_request_mib*1048576)
        r=run(idx,qs,profile,None,"warm local filesystem");r["calibration"]=cal;res.append(r);print(r["condition"],r["summary"],flush=True)
        suffix=idx.path/"suffix.npy";total=suffix.stat().st_size
        for delay in a.delays_ms:
            with _RangeServer(suffix,probe,delay/1000,a.bandwidth_mb_s*1e6) as srv:
                profile,cal=calibrate(lambda pos,n:srv.read("/probe",pos,n,probe.stat().st_size),probe.stat().st_size)
                profile=replace(profile,max_request_bytes=a.max_request_mib*1048576)
                r=run(idx,qs,profile,lambda pos,n:srv.read("/suffix",pos,n,total),f"loopback HTTP {delay:g} ms injected, {a.bandwidth_mb_s:g} MB/s paced")
                r["calibration"]=cal;res.append(r);print(r["condition"],r["summary"],flush=True)
    with a.output.open("x",encoding="utf-8") as f:json.dump(res,f,indent=2)
    return 0 if all(x["disagreements"]==0 for x in res) else 1
if __name__=="__main__":raise SystemExit(main())
