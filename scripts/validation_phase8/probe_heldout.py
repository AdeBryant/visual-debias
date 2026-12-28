"""Frozen Phase 8 heldout: group-affine INT8 for muSAM, INT4 for Slideflow.
Run only after development decision. No retuning on these datasets.
"""
from pathlib import Path
import sys,os,json,time,argparse
import numpy as np
import torch,zarr
ROOT=Path(os.environ["VISUAL_DEBIAS_PHASE8_ROOT"]).resolve()
OLD=Path(os.environ["VISUAL_DEBIAS_PHASE7_ROOT"]).resolve()
P7CODE=Path(__file__).resolve().parent.parent/"validation_phase7"
ROOT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(P7CODE))
os.chdir(OLD)
import benchmark_microsam as sam
import benchmark_slideflow as slide
from rowcodec import pack,Reader,qencode,qdecode,bytes_dir
from probe_dev import write,p95
def store_arr(g,k,x,chunks):
    za=g.create_array(k,shape=x.shape,dtype=x.dtype,chunks=chunks);za[:]=x
def qzarr(root,grid,valid=None,centers=None,bits=4,attrs=None,tile=False):
    g=zarr.open_group(str(root),mode="w")
    g.attrs.update({"bits":bits,"shape":list(grid.shape),"extra":attrs})
    h,w,c=grid.shape;v=np.ones((h,w),bool) if valid is None else valid
    arrays=qencode(np.ascontiguousarray(grid[v]),bits)
    for k,a in arrays.items():
        dense=np.zeros((h,w)+a.shape[1:],dtype=a.dtype);dense[v]=a
        chunks=(h,w) + a.shape[1:] if tile else (4,4)+a.shape[1:]
        store_arr(g,k,dense,chunks)
    if valid is not None:store_arr(g,"valid",valid,(4,4))
    if centers is not None:store_arr(g,"center",centers,(4,4,2))
    return g
def zroi(g,y0,x0,y1,x1):
    h,w,c=g.attrs["shape"];bits=g.attrs["bits"]
    shape=(y1-y0,x1-x0,c)
    a={k:np.asarray(g[k][y0:y1,x0:x1]).reshape((-1,)+g[k].shape[2:]) for k in ("codes","lo","scale")}
    return qdecode(a,bits).reshape(shape)
def slide_test():
    # Training data/head/query were frozen from old train; no heldout samples in fit.
    slide.RUN=Path("slideflow-pilot-level0");h=slide.head();q,ql=slide.query_plan()
    slide.RUN=ROOT/"heldout-slide";slide.prepare(slide.TEST)
    all_={}
    for name in slide.TEST:
        x,v,c,l=slide.get(name);keep=v&(l>=0)
        if len(np.unique(l[keep]))!=2:
            all_[name]={"gate":False,"reason":"missing one annotated class after native extraction","counts":np.bincount(l[keep],minlength=2).tolist()};write(ROOT/"slide-heldout.json",all_);continue
        native,native_pred=slide.metric(h,x[keep],l[keep])
        p=slide.RUN/"native"/name
        fp16_path=p/"fp16.zarr";fp16=zarr.open_group(str(fp16_path),mode="r")
        fpmetric,_=slide.metric(h,x[keep].astype(np.float16).astype(np.float32),l[keep])
        rroot=ROOT/"heldout-slide"/"int4"/name
        m=pack(rroot,x,v,c,"int4",attrs={"source":name,"coord_convention":"level0 centers x,y grid y,x"})
        r=Reader(rroot);rec=r.roi(0,0,x.shape[0],x.shape[1])
        assert np.array_equal(r.rowmap>=0,v) and np.array_equal(np.load(rroot/"centers.npy"),c[v])
        quant,qp=slide.metric(h,rec[keep],l[keep])
        qpzpath=ROOT/"heldout-slide"/"int4-zarr"/name
        qz=qzarr(qpzpath,x,v,c,bits=4,attrs={"source":name,"coord_convention":"level0 centers x,y grid y,x"})
        zz=zroi(qz,0,0,x.shape[0],x.shape[1]);assert np.array_equal(zz,rec)
        coords=np.argwhere(keep);mat=slide.unit(x[keep]);rmat=slide.unit(rec[keep])
        refs=[slide.brute(a,mat,coords,10) for a in q]
        preds=[slide.brute(a,rmat,coords,10) for a in q]
        r10=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(refs,preds)]))
        p10=float(np.mean([l[z]==ql[i] for i,ls in enumerate(preds) for z in ls]))
        rp10=float(np.mean([l[z]==ql[i] for i,ls in enumerate(refs) for z in ls]))
        rng=np.random.default_rng(20261228);vs=np.argwhere(v);rng.shuffle(vs)
        rg=[(int(y),int(x0),min(int(y)+4,x.shape[0]),min(int(x0)+4,x.shape[1])) for y,x0 in vs[:64]]
        ts={k:[] for k in ("row","fp16_zarr","int4_zarr","fp32_npy")}
        for rep in range(3):
            for y,x0,y1,x1 in rg:
                methods={"row":lambda:r.roi(y,x0,y1,x1),"fp16_zarr":lambda:fp16["grid"][y:y1,x0:x1].astype(np.float32),"int4_zarr":lambda:zroi(qz,y,x0,y1,x1),"fp32_npy":lambda:np.asarray(x[y:y1,x0:x1]).copy()}
                for k in (list(methods) if rep%2==0 else list(reversed(methods))):
                    t=time.perf_counter();z=methods[k]();ts[k].append((time.perf_counter()-t)*1000)
                    if k in ("row","int4_zarr"):assert np.array_equal(z,rec[y:y1,x0:x1])
        sz={"row":bytes_dir(rroot),"fp16_zarr":bytes_dir(fp16_path),"int4_zarr":bytes_dir(qpzpath),"fp16_sparse":bytes_dir(p/"fp16-bag")}
        latency={k:p95(v) for k,v in ts.items()}
        gate=sz["row"]<=.8*sz["fp16_zarr"] and quant["balanced_accuracy"]>=native["balanced_accuracy"]-.01 and quant["auroc"]>=native["auroc"]-.01 and p10>=rp10-.01 and r10>=.8 and latency["row"]<=1.1*latency["fp16_zarr"]
        all_[name]={"native":native,"fp16":fpmetric,"int4":quant,"raw_pred_agreement":float(np.mean(native_pred==qp)),
            "original_r10":r10,"p10":p10,"native_p10":rp10,"n_queries":len(q),"bytes":sz,"roi_p95_ms":latency,
            "gate":bool(gate),"native_meta":json.loads((p/"meta.json").read_text())}
        print("SLIDE HELDOUT",name,{k:v for k,v in all_[name].items() if k!="native_meta"},flush=True)
        write(ROOT/"slide-heldout.json",all_)
def sam_test():
    sam.RUN=ROOT/"heldout-sam"
    sam.prepare("test")
    names=[n for n,*_ in sam.pair_list("test")];sam.create_fp16("test",names)
    predictor=sam.get_predictor();rows=[];total={a:[] for a in ("native","fp16","row","int8_zarr")}
    costs={a:0 for a in total};per={}
    def click(em,q):
        sam.synchronize();t=time.perf_counter()
        ms,sc,_=sam.prompts.segment_from_points(predictor,np.array([q["point"]]),np.array([1]),image_embeddings=em,return_all=True)
        sam.synchronize();return np.asarray(ms[0],bool),int(np.argmax(sc)),(time.perf_counter()-t)*1000
    for name in names:
        f0=sam.native_group("test",name);f=f0["features"];trace=json.loads((sam.RUN/"test"/"traces"/f"{name}.json").read_text())
        root=ROOT/"heldout-sam"/"int8"/name;zroot=ROOT/"heldout-sam"/"int8-zarr"/name;tiles={};ztiles={}
        for k in sorted(f.array_keys(),key=int):
            x=sam.as_hwc(f[k][:]);p=root/k
            pack(p,x,profile="int8",attrs=sam.attrd(f[k]));r=Reader(p)
            z=qzarr(zroot/k,x,bits=8,attrs=sam.attrd(f[k]),tile=True)
            assert np.array_equal(r.roi(0,0,x.shape[0],x.shape[1]),zroi(z,0,0,x.shape[0],x.shape[1]))
            tiles[k]=sam.TileView(sam.attrd(f[k]),lambda r=r:sam.as_bchw(r.roi(0,0,r.shape[0],r.shape[1])))
            ztiles[k]=sam.TileView(sam.attrd(f[k]),lambda z=z,h=x.shape[0],w=x.shape[1]:sam.as_bchw(zroi(z,0,0,h,w)))
        for rt in (root,zroot):write(rt/"group.json",{"root_attrs":sam.attrd(f0),"features_attrs":sam.attrd(f)})
        arms={"native":sam.open_arm("test",name,"native"),"fp16":sam.open_arm("test",name,"fp16"),
            "row":sam.imp(sam.FeatureView(sam.attrd(f),tiles)),"int8_zarr":sam.imp(sam.FeatureView(sam.attrd(f),ztiles))}
        sizes={"native":bytes_dir(sam.native_path("test",name)),"fp16":bytes_dir(sam.RUN/"test"/"fp16"/(name+".zarr")),"row":bytes_dir(root),"int8_zarr":bytes_dir(zroot)}
        for a in costs:costs[a]+=sizes[a]
        if not trace:
            per[name]={"bytes":sizes,"trace_count":0};continue
        for a in arms.values():click(a,trace[0])
        result={a:[] for a in arms};scores={a:[] for a in arms};times={a:[] for a in arms}
        for rep in range(2):
            for a in (list(arms) if rep%2==0 else list(reversed(arms))):
                for q in trace:
                    mask,score,ms=click(arms[a],q);times[a].append(ms)
                    if rep==0:result[a].append(mask);scores[a].append(score)
        for a in total:total[a]+=times[a]
        for i,q in enumerate(trace):
            ref=result["native"][i];rr={"name":name,"kind":q["kind"],"native_area":int(ref.sum())}
            for a in ("fp16","row","int8_zarr"):
                m=result[a][i];rr[a]={"iou":sam.iou(ref,m),"disappeared":bool(ref.any() and not m.any()),"switch":scores[a][i]!=scores["native"][i]}
            assert rr["row"]==rr["int8_zarr"]
            rows.append(rr)
        per[name]={"bytes":sizes,"trace_count":len(trace),"p95_ms":{a:p95(ts) for a,ts in times.items()}}
        print("SAM HELDOUT",name,per[name],flush=True)
        write(ROOT/"sam-heldout-partial.json",{"per_image":per,"rows":rows,"bytes":costs})
    stats={a:{"bytes":costs[a],"p95_ms":p95(ts)} for a,ts in total.items()}
    for a in ("fp16","row","int8_zarr"):
        vals=[r[a]["iou"] for r in rows if r["native_area"]>0]
        stats[a].update(median_iou=float(np.median(vals)),p05_iou=float(np.percentile(vals,5)),min_iou=float(min(vals)),disappeared=sum(r[a]["disappeared"] for r in rows),switch=sum(r[a]["switch"] for r in rows),n_nonempty=len(vals))
    v=stats["row"]
    v["gate"]=bool(v["bytes"]<=.8*stats["fp16"]["bytes"] and v["bytes"]<=.5*stats["native"]["bytes"] and v["median_iou"]>=.99 and v["p05_iou"]>=.95 and not v["disappeared"] and v["p95_ms"]<=1.1*stats["fp16"]["p95_ms"])
    write(ROOT/"sam-heldout.json",{"per_image":per,"stats":stats,"rows":rows})
    print("SAM HELDOUT FINAL",stats,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("arm",choices=("slide","sam","both"));a=p.parse_args();torch.set_num_threads(4)
    if a.arm in ("sam","both"):sam_test()
    if a.arm in ("slide","both"):slide_test()


