"""Verify the release-candidate API on independent real upstream features.
No new model fitting or feature-selection changes.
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
from visual_debias.raw_feature import write_raw_features,RawFeatureArray
from rowcodec import Reader,bytes_dir
import benchmark_microsam as sam
import benchmark_slideflow as slide
from probe_dev import write,p95
def sam_api():
    sam.RUN=ROOT/"heldout-sam";names=[n for n,*_ in sam.pair_list("test")]
    pred=sam.get_predictor()
    results={"per_image":{},"exact_reconstruction_tiles":0,"rows":[]};timing={k:[] for k in ("native","fp16","raw_api")};bytes_={k:0 for k in timing}
    def click(em,q):
        sam.synchronize();t=time.perf_counter()
        out,score,_=sam.prompts.segment_from_points(pred,np.array([q["point"]]),np.array([1]),image_embeddings=em,return_all=True)
        sam.synchronize();return np.asarray(out[0],bool),int(np.argmax(score)),(time.perf_counter()-t)*1000
    for name in names:
        src=sam.native_group("test",name);f=src["features"];trace=json.loads((sam.RUN/"test"/"traces"/f"{name}.json").read_text())
        dest=ROOT/"production-sam"/name;dest.mkdir(parents=True,exist_ok=True)
        tiles={};opened=[]
        for k in sorted(f.array_keys(),key=int):
            x=sam.as_hwc(f[k][:]);p=dest/k
            if not p.exists():write_raw_features(p,x,bits=8,metadata=sam.attrd(f[k]))
            r=RawFeatureArray(p);opened.append(r)
            ref=Reader(ROOT/"heldout-sam"/"int8"/name/k)
            assert np.array_equal(r[:],ref.roi(0,0,x.shape[0],x.shape[1]))
            results["exact_reconstruction_tiles"]+=1
            tiles[k]=sam.TileView(r.metadata,lambda r=r:sam.as_bchw(r[:]))
            del ref
        write(dest/"group.json",{"root_attrs":sam.attrd(src),"features_attrs":sam.attrd(f)})
        arms={"native":sam.open_arm("test",name,"native"),"fp16":sam.open_arm("test",name,"fp16"),"raw_api":sam.imp(sam.FeatureView(sam.attrd(f),tiles))}
        costs={"native":bytes_dir(sam.native_path("test",name)),"fp16":bytes_dir(sam.RUN/"test"/"fp16"/(name+".zarr")),"raw_api":bytes_dir(dest)}
        for k in costs:bytes_[k]+=costs[k]
        if trace:
            for a in arms.values():click(a,trace[0])
            output={k:[] for k in arms};scores={k:[] for k in arms};t={k:[] for k in arms}
            for rep in range(2):
                for k in (list(arms) if rep==0 else list(reversed(arms))):
                    for q in trace:
                        m,sc,ms=click(arms[k],q);t[k].append(ms)
                        if rep==0:output[k].append(m);scores[k].append(sc)
            for k in arms:timing[k]+=t[k]
            for i,q in enumerate(trace):
                baseline=output["native"][i]
                row={"name":name,"kind":q["kind"],"native_area":int(baseline.sum())}
                for k in ("fp16","raw_api"):
                    v=output[k][i];row[k]={"iou":sam.iou(baseline,v),"disappeared":bool(baseline.any() and not v.any()),"switch":scores[k][i]!=scores["native"][i]}
                results["rows"].append(row)
            results["per_image"][name]={"bytes":costs,"trace_count":len(trace),"p95_ms":{k:p95(v) for k,v in t.items()}}
        for r in opened:r.close()
        print("API SAM",name,results["exact_reconstruction_tiles"],flush=True)
        write(ROOT/"production-sam-partial.json",results)
    s={k:{"bytes":bytes_[k],"p95_ms":p95(timing[k])} for k in timing}
    for k in ("fp16","raw_api"):
        v=[r[k]["iou"] for r in results["rows"] if r["native_area"]>0];s[k].update(median_iou=float(np.median(v)),p05_iou=float(np.percentile(v,5)),min_iou=float(min(v)),nonempty=len(v),switch=sum(r[k]["switch"] for r in results["rows"]),disappeared=sum(r[k]["disappeared"] for r in results["rows"]))
    v=s["raw_api"];v["gate"]=bool(v["bytes"]<=.8*s["fp16"]["bytes"] and v["bytes"]<=.5*s["native"]["bytes"] and v["median_iou"]>=.99 and v["p05_iou"]>=.95 and v["disappeared"]==0 and v["p95_ms"]<=1.1*s["fp16"]["p95_ms"])
    results["stats"]=s;write(ROOT/"production-sam.json",results);print("API SAM FINAL",s,flush=True)
def slide_api():
    slide.RUN=Path("slideflow-pilot-level0");q,ql=slide.query_plan();h=slide.head()
    sources=[(slide.RUN,"tumor_084"),(ROOT/"heldout-slide","test_065"),(ROOT/"heldout-slide","test_046")]
    # Supplemental test slides are included iff the frozen selection's native extraction exists.
    selection=ROOT/"slide-repair-data"/"selection.json"
    if selection.exists():
        for row in json.loads(selection.read_text())["chosen"]:
            if (ROOT/"heldout-slide"/"native"/row["name"]/"meta.json").exists():sources.append((ROOT/"heldout-slide",row["name"]))
    all_={}
    for path,name in sources:
        slide.RUN=path;x,v,c,l=slide.get(name)
        p=ROOT/"production-wsi"/name
        if not p.exists():write_raw_features(p,x,bits=4,valid=v,coordinates=c,metadata={"source":name,"coordinate_convention":"level0 center x,y; grid y,x"})
        ref=path/"native"/name/"fp16.zarr";fp=zarr.open_group(str(ref),mode="r")
        with RawFeatureArray(p) as r:
            rec=r[:];assert np.array_equal(r.valid_roi(0,0,*r.shape[:2]),v)
            coord,mask=r.coordinates_roi(0,0,*r.shape[:2]);assert np.array_equal(coord[v],c[v])
            proto=ROOT/"slide-dev"/"int4" if name=="tumor_084" else ROOT/"heldout-slide"/"int4"/name
            parity=None
            if (proto/"manifest.json").exists():
                rr=Reader(proto);parity=bool(np.array_equal(rec,rr.roi(0,0,*r.shape[:2])));assert parity
            # All native QC-valid gallery, separately from original annotation-filtered gate.
            ij=np.argwhere(v);raw=x[v].astype(np.float64);raw_norm=np.linalg.norm(raw,axis=1)
            restored=rec[v].astype(np.float64);restore_norm=np.linalg.norm(restored,axis=1)
            recalls=[];cover={k:[] for k in (10,20,50,100)};time_score=[]
            for query in q:
                a=query.astype(np.float64);an=np.linalg.norm(a)
                raw_s=(raw@a)/(np.maximum(raw_norm,1e-30)*an);rec_s=(restored@a)/(np.maximum(restore_norm,1e-30)*an)
                raw_order=np.lexsort((np.arange(len(raw_s)),-raw_s));order=np.lexsort((np.arange(len(rec_s)),-rec_s))
                t=time.perf_counter();got=r.search(query,k=10,chunk_rows=512);time_score.append((time.perf_counter()-t)*1000)
                assert np.array_equal(got.coordinates,ij[order[:10]])
                target=set(raw_order[:10])
                recalls.append(len(target&set(order[:10]))/10)
                for k in cover:cover[k].append(len(target&set(order[:k]))/10)
            rng=np.random.default_rng(20261228);vs=np.argwhere(v);rng.shuffle(vs);ts={"production":[],"fp16_zarr":[],"fp32_npy":[]}
            for y,x0 in vs[:64]:
                y=int(y);x0=int(x0);y1=min(y+4,x.shape[0]);x1=min(x0+4,x.shape[1])
                for k,f in [("production",lambda:r.decode_roi(y,x0,y1,x1)),("fp16_zarr",lambda:fp["grid"][y:y1,x0:x1].astype(np.float32)),("fp32_npy",lambda:np.array(x[y:y1,x0:x1]))]:
                    t=time.perf_counter();a=f();ts[k].append((time.perf_counter()-t)*1000)
                    if k=="production":assert np.array_equal(a,rec[y:y1,x0:x1])
            out={"real_grid_shape":list(x.shape),"valid_cells":int(v.sum()),"exact_prototype_parity":parity,"raw_api_bytes":r.storage_bytes,"fp16_zarr_bytes":bytes_dir(ref),
                 "all_valid_original_r10":float(np.mean(recalls)),"all_valid_original_top10_shortlist_coverage":{str(k):float(np.mean(vals)) for k,vals in cover.items()},
                 "roi_p95_ms":{k:p95(t) for k,t in ts.items()},"bounded_reconstructed_scan_p95_ms":p95(time_score),"reconstructed_scan_exact_queries":len(q)}
            keep=v&(l>=0)
            if len(np.unique(l[keep]))==2:
                rm,_=slide.metric(h,x[keep],l[keep]);qm,_=slide.metric(h,rec[keep],l[keep]);out["fixed_head"]={"native":rm,"stored":qm}
            else:out["fixed_head"]=None
            all_[name]=out;write(ROOT/"production-wsi.json",all_);print("API WSI",name,out,flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("arm",choices=("sam","slide","both"));cmd=a.parse_args();torch.set_num_threads(4)
    if cmd.arm in ("sam","both"):sam_api()
    if cmd.arm in ("slide","both"):slide_api()


