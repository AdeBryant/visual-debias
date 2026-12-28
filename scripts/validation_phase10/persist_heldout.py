from pathlib import Path
import sys,json,time,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
UP=ROOT/"AnomalyDINO-dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0";P8=ROOT.parent/"phase8-fidelity-v1"
sys.path[:0]=[str(ROOT/"deps"),str(UP),str(P8/"package")]
import faiss,cv2,zarr,numcodecs
from sklearn.metrics import roc_auc_score,average_precision_score
from src.post_eval import mean_top1p
from visual_debias.raw_feature import RawFeatureArray,write_raw_features,_decode
faiss.omp_set_num_threads(4)
outdir=ROOT/"persist-heldout";outdir.mkdir(exist_ok=False)
test=ROOT/"capture-heldout"/"test";cal=ROOT/"capture-heldout"/"cal"
bank=np.load(test/"bank.npy");n,d=bank.shape
native=json.loads((test/"native.json").read_text());nativecal=json.loads((cal/"native.json").read_text())
assert np.array_equal(bank,np.load(cal/"bank.npy"))
metadata={"native_bank_sha256":native["bank_sha256"],"shape":[n,d],"metric":"L2_normalized","upstream":"dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0","reference_files":sorted(p.name for p in (ROOT/"dataset-heldout"/"pcb1"/"train"/"good").glob("*"))}
meta=json.dumps(metadata,sort_keys=True)
codec=numcodecs.Blosc(cname="zstd",clevel=3,shuffle=numcodecs.Blosc.SHUFFLE)
def size(p):return sum(q.stat().st_size for q in p.rglob("*") if q.is_file())
def stat(a):return {"p50":float(np.median(a)),"p95":float(np.percentile(a,95))}
def store(name):
    p=outdir/name;p.mkdir();(p/"bank_metadata.json").write_text(meta);return p
paths={}
p=store("fp32-npy");np.save(p/"bank.npy",bank);paths["fp32-npy"]=p
for kind,typ in (("fp32-zarr","float32"),("fp16-zarr","float16")):
    p=store(kind);z=zarr.open_array(str(p/"bank.zarr"),mode="w",shape=bank.shape,chunks=(256,d),dtype=typ,zarr_format=2,compressor=codec);z[:]=bank.astype(typ);paths[kind]=p
for bits in (4,):
    name=f"int{bits}";p=store(name);write_raw_features(p/"bank",bank[None],bits=bits,metadata=metadata);paths[name]=p
    pz=store(name+"-same-code-zarr");group=zarr.open_group(str(pz/"bank.zarr"),mode="w",zarr_format=2)
    for a in ("codes","offset","scale"):
        x=np.load(p/"bank"/(a+".npy"));z=group.create_array(a,shape=x.shape,dtype=x.dtype,chunks=(256,)+x.shape[1:],compressor=codec);z[:]=x
    paths[name+"-same-code-zarr"]=pz
def reopen(name,renorm=True):
    p=paths[name]
    if name=="fp32-npy":b=np.load(p/"bank.npy")
    elif name.startswith("fp"):b=zarr.open_array(str(p/"bank.zarr"),mode="r")[:].astype(np.float32)
    elif name.endswith("same-code-zarr"):
        bits=int(name[3]);g=zarr.open_group(str(p/"bank.zarr"),mode="r");b=_decode(g["codes"][:],g["offset"][:],g["scale"][:],bits,d)
    else:
        with RawFeatureArray(p/"bank") as f:b=f[0,:,:]
    b=np.ascontiguousarray(b,dtype=np.float32)
    if renorm and not name.startswith("fp32"):faiss.normalize_L2(b)
    return b
for bits in (4,):assert np.array_equal(reopen(f"int{bits}",False),reopen(f"int{bits}-same-code-zarr",False))
def load_queries(src,des):
    out=[]
    for i,r in enumerate(des["images"]):
        m=np.load(src/r["map_path"]);query=np.load(src/f"query-{i:03d}.npz")
        mask=m.ravel()!=0
        # Explicit check: no zero-valued valid patch lost; identical native values and order.
        assert int(mask.sum())==r["query_n"] and np.array_equal(m.ravel()[mask],(query["distance"].ravel()/2).astype(np.float64))
        # Ground truth at patch-grid resolution, positive if any source pixel is anomalous
        pos=r["key"].startswith("bad/")
        if pos:
            fname=Path(r["key"]).stem+".png"
            gt=cv2.imread(str(ROOT/"dataset-heldout"/"pcb1"/"ground_truth"/"bad"/fname),cv2.IMREAD_GRAYSCALE)
            assert gt is not None
            gt=(cv2.resize((gt>0).astype(np.float32),(m.shape[1],m.shape[0]),interpolation=cv2.INTER_AREA)>0)
        else:gt=np.zeros(m.shape,bool)
        out.append((r["key"],query["q"],query["distance"].ravel(),query["neighbor"].ravel(),m,mask,gt))
    return out
tests=load_queries(test,native);cals=load_queries(cal,nativecal)
def eval_variant(name):
    times=[];idx=None;b=None
    for i in range(5):
        t=time.perf_counter();b0=reopen(name);idx0=faiss.IndexFlatL2(d);idx0.add(b0);times.append((time.perf_counter()-t)*1000);idx=idx0;b=b0
    if name.startswith("fp32"):assert np.array_equal(b,bank)
    def run(items):
        out=[];gt=[];maps=[];lat=[];err=[];nn=[];scoreerr=[]
        for key,q,d0,nn0,m,mask,g in items:
            t=time.perf_counter();dist,j=idx.search(q,k=1);lat.append((time.perf_counter()-t)*1000)
            new=np.zeros(m.size,dtype=np.float64);new[mask]=dist.ravel()/2;new=new.reshape(m.shape)
            out.append(float(mean_top1p(new.ravel())));scoreerr.append(abs(out[-1]-float(mean_top1p(m.ravel()))))
            gt.extend(g.ravel());maps.extend(new.ravel());err.extend(abs(dist.ravel()-d0)/2);nn.extend(j.ravel()==nn0)
        return {"scores":out,"gt":gt,"maps":maps,"batch_ms":stat(lat),"patch_abs_error":stat(err),"image_abs_error":stat(scoreerr),"neighbor_agreement":float(np.mean(nn))}
    a=run(tests);c=run(cals)
    labels=np.array([k[0].startswith("bad/") for k in tests])
    return {"bytes":size(paths[name]),"open_plus_faiss_add_ms":stat(times),"bank_in_memory_fp32_bytes":b.nbytes,"faiss_index_vector_payload_bytes":n*d*4,"batch_ms":a["batch_ms"],"patch_abs_error":a["patch_abs_error"],"image_abs_error":a["image_abs_error"],"neighbor_agreement":a["neighbor_agreement"],"image_auc":float(roc_auc_score(labels,a["scores"])),"image_ap":float(average_precision_score(labels,a["scores"])),"patch_ap":float(average_precision_score(a["gt"],a["maps"])),"patch_auc":float(roc_auc_score(a["gt"],a["maps"])),"test_scores":a["scores"],"cal_scores":c["scores"]}
out={}
for name in paths:
    out[name]=eval_variant(name)
    print(name,{k:v for k,v in out[name].items() if k not in ("test_scores","cal_scores")},flush=True)
base=out["fp32-npy"]
assert np.array_equal(base["test_scores"],[r["score"] for r in native["images"]])
assert np.array_equal(base["cal_scores"],[r["score"] for r in nativecal["images"]])
threshold=float(np.quantile(base["cal_scores"],.95));labels=np.array([k[0].startswith("bad/") for k in tests])
for k,v in out.items():
    pred=np.array(v["test_scores"])>threshold;v["native_threshold"]=threshold;v["false_pos"]=int(np.sum(pred&~labels));v["false_neg"]=int(np.sum(~pred&labels))
    v["gate_pass"]=bool(v["bytes"]<=.75*out["fp16-zarr"]["bytes"] and v["image_auc"]>=base["image_auc"]-.01 and v["image_ap"]>=base["image_ap"]-.01 and v["patch_ap"]>=base["patch_ap"]-.02)
    # One additional aggregate misclassification at native-only calibrated threshold maximum.
    nb=(np.array(base["test_scores"])>threshold)!=labels
    v["gate_pass"]=bool(v["gate_pass"] and v["false_pos"]+v["false_neg"]<=int(nb.sum())+1)
result={"dataset":"VisA PCB1 frozen independent category subset","bank":metadata,"n_ref_images":16,"test_n":len(tests),"cal_n":len(cals),"numeric_zero_mask_check":"all native patch counts match nonzero maps, paired original distances parity","variants":out,"scope":"Actual upstream model extraction and detector were executed first; paired replay uses unchanged native Faiss batch, mean_top1p, exact same query maps and masks. Patch-grid GT from area-positive resized true masks, not official full-resolution segmentation metric. Bank reopen times warm, not feature encoder speed. All reconstructed baselines materialize bank FP32 and Faiss copy; no live memory reduction claim."}
(ROOT/"persist-heldout.json").write_text(json.dumps(result,indent=2))


