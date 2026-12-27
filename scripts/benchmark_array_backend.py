"""Downstream cache-reuse benchmark: NPY vs Zarr vs SpatialPQ in Xarray/Dask.

Input arrays must be authorized HWC, unit-normalized FP16 or FP32 dense features
and matching HW integer native-token labels. Scene-disjoint train/test required.
No external datasets or weights are downloaded. All results include first-open
and warm ROI/full-classifier timing; not physical I/O or vision encoder timing.
"""
from __future__ import annotations
from pathlib import Path
import argparse,json,time
import numpy as np


def _bytes(p):
    p=Path(p)
    return p.stat().st_size if p.is_file() else sum(x.stat().st_size for x in p.rglob("*") if x.is_file())


class _NpyReader:
    """Avoid Dask copying/hashing the full raw NumPy mmap at graph creation."""
    def __init__(self,path):
        self.path=Path(path)
        self._mm=np.load(self.path,mmap_mode="r",allow_pickle=False)
        self.shape=self._mm.shape;self.ndim=self._mm.ndim;self.dtype=self._mm.dtype
    def __getitem__(self,key):return self._mm[key]
    def close(self):self._mm._mmap.close()


def _head_prediction(a,head):
    import xarray as xr
    def predict(x):
        shape=x.shape[:-1]
        return head.predict(x.reshape(-1,x.shape[-1]).astype(np.float32)).reshape(shape).astype(np.int32)
    return xr.apply_ufunc(predict,a,input_core_dims=[["feature"]],output_core_dims=[[]],
                          dask="parallelized",output_dtypes=[np.int32])


def _summary(pred,labels,classes):
    from sklearn.metrics import confusion_matrix
    cm=confusion_matrix(labels.ravel(),pred.ravel(),labels=classes)
    union=cm.sum(0)+cm.sum(1)-np.diag(cm)
    scores=np.divide(np.diag(cm),union,out=np.zeros(len(classes),dtype=float),where=union>0)
    return {"accuracy":float(np.trace(cm)/cm.sum()),"miou":float(scores[union>0].mean()),
            "class_iou":dict(zip(map(str,classes),map(float,scores))),"confusion":cm.tolist()}


def main(argv=None):
    import dask.array as da
    import xarray as xr
    import zarr
    import dask
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from visual_debias import SpatialPQCodec
    from visual_debias.xarray_backend import SpatialPQBackend
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",nargs=2,action="append",required=True,metavar=("FEATURES","LABELS"))
    p.add_argument("--test",nargs=2,action="append",required=True,metavar=("FEATURES","LABELS"))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--rank",type=int,default=96);p.add_argument("--block-size",type=int,default=16)
    p.add_argument("--samples-per-map",type=int,default=3000);p.add_argument("--iterations",type=int,default=8)
    p.add_argument("--centroids",type=int,default=256);p.add_argument("--seed",type=int,default=20261227)
    p.add_argument("--chunk",type=int,default=64);p.add_argument("--roi",type=int,default=32)
    p.add_argument("--queries",type=int,default=20);p.add_argument("--per-class",type=int,default=1500)
    args=p.parse_args(argv)
    if min(args.chunk,args.roi,args.queries,args.per_class)<=0:p.error("positive benchmark sizes required")
    train={Path(f).resolve() for f,l in args.train};test={Path(f).resolve() for f,l in args.test}
    if train&test or len(train)!=len(args.train) or len(test)!=len(args.test):p.error("distinct train/test feature paths required")
    args.output.mkdir(parents=True,exist_ok=False)
    def load(f,l):
        x=np.load(f,mmap_mode="r",allow_pickle=False);y=np.load(l,allow_pickle=False)
        if x.ndim!=3 or x.shape[:2]!=y.shape or x.dtype not in (np.float16,np.float32) or not np.issubdtype(y.dtype,np.integer):
            raise ValueError("expected HWC float features and matching HW integer labels")
        # SpatialPQ normalizes vectors. A baseline using unnormalized raw
        # activations would silently compare two different representations.
        for y0 in range(0,x.shape[0],64):
            for x0 in range(0,x.shape[1],64):
                norm=np.linalg.norm(np.asarray(x[y0:y0+64,x0:x0+64],dtype=np.float32),axis=-1)
                if not np.isfinite(norm).all() or np.max(np.abs(norm-1))>0.005:
                    raise ValueError("input features must already be unit normalized")
        return x,y
    rng=np.random.default_rng(args.seed);xx=[];yy=[];seen=[]
    for f,l in args.train:
        x,y=load(f,l);seen.append(np.unique(y))
        for c in np.unique(y):
            indices=np.flatnonzero(y.ravel()==c)
            ids=rng.choice(indices,min(len(indices),args.per_class),replace=False)
            xx.append(np.array(x[ids//x.shape[1],ids%x.shape[1]],dtype=np.float32))
            yy.append(np.full(len(ids),c))
    classes=np.unique(np.concatenate(seen))
    head=LogisticRegression(max_iter=300,random_state=args.seed).fit(np.concatenate(xx),np.concatenate(yy))
    t=time.perf_counter()
    codec=SpatialPQCodec.fit((np.load(f,mmap_mode="r",allow_pickle=False) for f,l in args.train),
                rank=args.rank,block_size=args.block_size,centroids=args.centroids,
                samples_per_map=args.samples_per_map,iterations=args.iterations,seed=args.seed)
    fit_seconds=time.perf_counter()-t
    rows=[]
    # Explicit same slicing and downstream classifier, single process,
    # synchronous Dask blocks; no physical disk bytes inferred from file size.
    for i,(f,l) in enumerate(args.test):
        x,y=load(f,l);h,w,c=x.shape
        if not np.all(np.isin(y,classes)):
            # Missing train classes are kept as zero-prediction classes for
            # task scoring; no held-out labels affect the fitted classifier.
            eval_classes=np.union1d(classes,np.unique(y))
        else:eval_classes=classes
        chunks=(min(h,args.chunk),min(w,args.chunk),c)
        root=args.output/f"scene-{i:02d}";root.mkdir()
        zr=root/"zarr";sp=root/"spatial"
        t=time.perf_counter()
        z=zarr.create_array(str(zr),shape=x.shape,dtype=x.dtype,chunks=chunks,
                            compressors=[zarr.codecs.ZstdCodec(level=3)],overwrite=False)
        for sy in range(0,h,chunks[0]):
            for sx in range(0,w,chunks[1]):
                z[sy:sy+chunks[0],sx:sx+chunks[1],:]=x[sy:sy+chunks[0],sx:sx+chunks[1],:]
        zarr_encode=time.perf_counter()-t;del z
        t=time.perf_counter()
        with codec.encode(x,sp):pass
        spatial_encode=time.perf_counter()-t
        q_rng=np.random.default_rng(args.seed+i)
        rh=min(h,args.roi);rw=min(w,args.roi)
        queries=[(int(q_rng.integers(h-rh+1)),int(q_rng.integers(w-rw+1))) for _ in range(args.queries)]
        rec={"test":Path(f).name,"shape":[h,w,c],"dtype":str(x.dtype),"chunk":chunks,
             "fit_seconds":fit_seconds,"encode_seconds":{"zarr":zarr_encode,"spatialpq":spatial_encode},
             "cache_files_bytes":{"npy":_bytes(f),"zarr":_bytes(zr),"spatialpq":_bytes(sp)},
             "methods":{},"roi_tokens":[rh,rw],"max_decoded_chunk_float32_bytes":int(np.prod(chunks)*4)}
        baseline=None;roi_baseline=[]
        for mode in ("npy","zarr","spatialpq"):
            start=time.perf_counter();reader=None;ds=None
            if mode=="npy":
                reader=_NpyReader(f);data=da.from_array(reader,chunks=chunks,name=False,fancy=False,meta=np.empty((0,0,0),dtype=reader.dtype))
                a=xr.DataArray(data,dims=("y","x","feature"))
            elif mode=="zarr":
                data=da.from_zarr(str(zr),chunks=chunks);a=xr.DataArray(data,dims=("y","x","feature"))
            else:
                engine="spatialpq" if "spatialpq" in xr.backends.list_engines() else SpatialPQBackend
                ds=xr.open_dataset(sp,engine=engine,chunks=dict(zip(("y","x","feature"),chunks)))
                a=ds.embedding
            first_open=time.perf_counter()-start
            times=[];errs=[]
            try:
                # First read is separate from repeated warm same-workload reads.
                fy,fx=queries[0];t=time.perf_counter()
                a.isel(y=slice(fy,fy+rh),x=slice(fx,fx+rw)).compute(scheduler="synchronous")
                first_roi=time.perf_counter()-t
                for k,(sy,sx) in enumerate(queries):
                    t=time.perf_counter()
                    v=a.isel(y=slice(sy,sy+rh),x=slice(sx,sx+rw)).compute(scheduler="synchronous").values
                    times.append((time.perf_counter()-t)*1000)
                    if mode=="npy":roi_baseline.append(v.astype(np.float32))
                    else:
                        vv=v.astype(np.float32);b=roi_baseline[k]
                        den=np.linalg.norm(vv,axis=-1)*np.linalg.norm(b,axis=-1)
                        errs.append(float(np.mean(np.sum(vv*b,axis=-1)/np.maximum(den,1e-12))))
                start=time.perf_counter()
                pred=_head_prediction(a,head).compute(scheduler="synchronous").values
                task_s=time.perf_counter()-start
                row=_summary(pred,y,eval_classes)
                row.update({"open_seconds":first_open,"first_roi_seconds":first_roi,"median_warm_roi_ms":float(np.median(times)),
                            "p95_warm_roi_ms":float(np.percentile(times,95)),"full_classifier_seconds":task_s,
                            "mean_roi_cosine_to_npy":float(np.mean(errs)) if errs else 1.0,
                            "prediction_agreement_to_npy":float(np.mean(pred==baseline)) if baseline is not None else 1.0})
                if mode=="npy":baseline=pred.copy()
                rec["methods"][mode]=row
            finally:
                if ds is not None:ds.close()
                if reader is not None:reader.close()
        if rec["methods"]["zarr"]["prediction_agreement_to_npy"]!=1.0:raise RuntimeError("lossless control changed predictions")
        rows.append(rec)
        (root/"result.json").write_text(json.dumps(rec,indent=2))
        print(json.dumps(rec),flush=True)
    result={"seeds":args.seed,"rank":args.rank,"block_size":args.block_size,"centroids":args.centroids,
            "versions":{"numpy":np.__version__,"dask":dask.__version__,"xarray":xr.__version__,"zarr":zarr.__version__,"sklearn":sklearn.__version__},
            "metric_scope":"native-token classifier on cached unit-normalized features; no encoder timing; warm local file, no physical I/O",
            "rows":rows}
    (args.output/"summary.json").write_text(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
