"""Development-only real upstream cache fidelity probes. Holdout is not opened here."""
from pathlib import Path
import sys,os,json,time,argparse
import numpy as np
import torch
import zarr
ROOT=Path(os.environ["VISUAL_DEBIAS_PHASE8_ROOT"]).resolve()
OLD=Path(os.environ["VISUAL_DEBIAS_PHASE7_ROOT"]).resolve()
P7CODE=Path(__file__).resolve().parent.parent/"validation_phase7"
ROOT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(P7CODE))
os.chdir(OLD)
from rowcodec import pack,Reader,PROFILES,bytes_dir,rel
from benchmark_slideflow import get,head,metric,query_plan,unit,brute,TRAIN,DEV
import benchmark_microsam as sam
def write(p,o):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,indent=2,sort_keys=True),encoding="utf-8")
def p95(x):return float(np.percentile(x,95))
def slide():
    x,v,c,l=get(DEV);keep=v&(l>=0)
    h=head();raw,raw_pred=metric(h,x[keep],l[keep])
    q,ql=query_plan();coords=np.argwhere(keep);mat=unit(x[keep]);raw_out=[brute(a,mat,coords,10) for a in q]
    raw_p=float(np.mean([l[r]==ql[i] for i,ls in enumerate(raw_out) for r in ls]))
    baseline_path=OLD/"slideflow-pilot-level0"/"native"/DEV/"fp16.zarr"
    fp=zarr.open_group(str(baseline_path),mode="r");f16_bytes=bytes_dir(baseline_path)
    rng=np.random.default_rng(20261228);vs=np.argwhere(v);rng.shuffle(vs)
    rg=[(int(y),int(x0),min(int(y)+4,x.shape[0]),min(int(x0)+4,x.shape[1])) for y,x0 in vs[:64]]
    ref_times=[]
    for y,x0,y1,x1 in rg:
        t=time.perf_counter();f=fp["grid"][y:y1,x0:x1].astype(np.float32);ref_times.append((time.perf_counter()-t)*1000)
    result={"native":raw,"native_semantic_p10":raw_p,"fp16_zarr_bytes":f16_bytes,
        "fp16_zarr_roi_p95_ms":p95(ref_times),"n_queries":len(q),"profiles":{}}
    for profile in PROFILES:
        root=ROOT/"slide-dev"/profile
        meta=pack(root,x,v,c,profile,attrs={"coord_convention":"level0 centers x,y; grid y,x","source":DEV})
        r=Reader(root);recon=r.roi(0,0,x.shape[0],x.shape[1])
        assert not recon[~v].any() and np.array_equal(r.rowmap>=0,v)
        assert np.array_equal(np.load(root/"centers.npy",allow_pickle=False),c[v])
        # Actual complete ROI, separate from repeated local reads.
        e=rel(x[v],recon[v])
        met,pred=metric(h,recon[keep],l[keep]);norm=unit(recon[keep])
        times=[];rr=[];ps=[]
        for i,a in enumerate(q):
            t=time.perf_counter();out=brute(a,norm,coords,10);times.append((time.perf_counter()-t)*1000)
            rr.append(len(set(out)&set(raw_out[i]))/10)
            ps.extend([l[z]==ql[i] for z in out])
        rt=[];zt=[]
        for y,x0,y1,x1 in rg:
            t=time.perf_counter();a=r.roi(y,x0,y1,x1);rt.append((time.perf_counter()-t)*1000)
            t=time.perf_counter();b=fp["grid"][y:y1,x0:x1].astype(np.float32);zt.append((time.perf_counter()-t)*1000)
            assert np.array_equal(a,recon[y:y1,x0:x1])
        size=bytes_dir(root);speed=p95(rt)/p95(zt)
        p10=float(np.mean(ps));r10=float(np.mean(rr))
        gate=size<=.8*f16_bytes and met["balanced_accuracy"]>=raw["balanced_accuracy"]-.01 and met["auroc"]>=raw["auroc"]-.01 and p10>=raw_p-.01 and r10>=.8 and speed<=1.1
        d={"metric":met,"bytes":size,"compression_vs_fp16_zarr":f16_bytes/size,"raw_pred_agreement":float(np.mean(raw_pred==pred)),"semantic_p10":p10,"original_r10":r10,
           "roi_p95_ms":p95(rt),"paired_fp16_zarr_roi_p95_ms":p95(zt),"resident_recon_brute_p95_ms":p95(times),"rel_l2_median":float(np.median(e)),"rel_l2_p95":p95(e),"mode_stats":meta["stats"],"gate":bool(gate)}
        result["profiles"][profile]=d
        print("SLIDE",profile,d,flush=True);write(ROOT/"slide-dev.json",result)
def microsam():
    name="im2";role="dev";g=sam.native_group(role,name);f=g["features"];trace=json.loads((sam.RUN/role/"traces"/f"{name}.json").read_text())
    predictor=sam.get_predictor()
    sam.create_fp16(role,[name])
    native=sam.open_arm(role,name,"native");fp16=sam.open_arm(role,name,"fp16")
    values={};meta={}
    for profile in PROFILES:
        root=ROOT/"sam-dev"/profile
        tiles={};mode_stats={};all_errors=[]
        for k in sorted(f.array_keys(),key=int):
            x=sam.as_hwc(f[k][:]);p=root/k
            m=pack(p,x,profile=profile,attrs=sam.attrd(f[k]));r=Reader(p)
            rec=r.roi(0,0,x.shape[0],x.shape[1]);e=rel(x.reshape(-1,x.shape[-1]),rec.reshape(-1,x.shape[-1]))
            all_errors.extend(e.tolist());mode_stats[k]=m["stats"]
            tiles[k]=sam.TileView(sam.attrd(f[k]),lambda r=r:sam.as_bchw(r.roi(0,0,r.shape[0],r.shape[1])))
        write(root/"group.json",{"root_attrs":sam.attrd(g),"features_attrs":sam.attrd(f)})
        values[profile]=sam.imp(sam.FeatureView(sam.attrd(f),tiles))
        meta[profile]={"bytes":bytes_dir(root),"mode_stats":mode_stats,"rel_l2_median":float(np.median(all_errors)),"rel_l2_p95":p95(all_errors)}
    arms={"native":native,"fp16":fp16,**values}
    # Warm up every arm with the same first prompt, then alternate arm order by repeat so no arm always first.
    def click(em,q):
        sam.synchronize();t=time.perf_counter()
        ms,sc,_=sam.prompts.segment_from_points(predictor,np.array([q["point"]]),np.array([1]),image_embeddings=em,return_all=True)
        sam.synchronize();return np.asarray(ms[0],bool),int(np.argmax(sc)),(time.perf_counter()-t)*1000
    for a in arms.values():click(a,trace[0])
    outputs={a:[] for a in arms};scores={a:[] for a in arms};times={a:[] for a in arms}
    for rep in range(3):
        for a in (list(arms) if rep%2==0 else list(reversed(arms))):
            for ind,q in enumerate(trace):
                mask,score,ms=click(arms[a],q);times[a].append(ms)
                if rep==0:outputs[a].append(mask);scores[a].append(score)
    fp16_bytes=bytes_dir(sam.RUN/role/"fp16"/(name+".zarr"))
    native_bytes=bytes_dir(sam.native_path(role,name))
    result={"native":{"bytes":native_bytes,"p95_ms":p95(times["native"])},"fp16":{"bytes":fp16_bytes,"p95_ms":p95(times["fp16"])},"profiles":{}}
    for a in ["fp16",*PROFILES]:
        ref=outputs["native"];cmp=outputs[a]
        nonempty=[sam.iou(b,c) for b,c in zip(ref,cmp) if b.any()]
        disappeared=sum(bool(b.any() and not c.any()) for b,c in zip(ref,cmp))
        d={"median_iou":float(np.median(nonempty)),"p05_iou":float(np.percentile(nonempty,5)),"min_iou":float(min(nonempty)),"disappeared":disappeared,"candidate_changes":sum(b!=c for b,c in zip(scores["native"],scores[a])),"p95_ms":p95(times[a]),"nonempty":len(nonempty),"n_clicks":len(times[a])}
        if a=="fp16":result["fp16"].update(d);continue
        d.update(meta[a]);d["compression_vs_fp16_zarr"]=fp16_bytes/d["bytes"];d["compression_vs_native"]=native_bytes/d["bytes"]
        gate=d["compression_vs_fp16_zarr"]>=1.25 and d["compression_vs_native"]>=2 and d["median_iou"]>=.99 and d["p05_iou"]>=.95 and not disappeared and d["p95_ms"]<=1.1*result["fp16"]["p95_ms"]
        d["gate"]=bool(gate);result["profiles"][a]=d;print("SAM",a,{k:v for k,v in d.items() if k!="mode_stats"},flush=True)
    write(ROOT/"sam-dev.json",result)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("arm",choices=("slide","sam","both"));a=p.parse_args()
    torch.set_num_threads(4)
    if a.arm in ("slide","both"):slide()
    if a.arm in ("sam","both"):microsam()


