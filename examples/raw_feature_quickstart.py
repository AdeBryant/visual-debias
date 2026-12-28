"""No-weight quickstart: a sparse raw feature store, ROI, and bounded row access."""
from __future__ import annotations
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from visual_debias import write_raw_features, open_feature_array

def quickstart(path: Path, *, arrays=False, torch_device=None):
    rng=np.random.default_rng(42)
    # Replace this HWC array with a real model's output. These are synthetic values.
    features=rng.normal(size=(64,48,129)).astype(np.float32)
    valid=np.ones(features.shape[:2],bool)
    valid[12:22,8:20]=False
    features[0,0]=0
    write_raw_features(path, features, bits=8, valid=valid, metadata={"example":"synthetic"})
    with open_feature_array(path) as store:
        roi=store[10:25,5:25]
        roi_mask=store.valid_roi(10,5,25,25)
        assert roi.shape==(15,20,129)
        assert np.array_equal(roi_mask,valid[10:25,5:25])
        assert np.all(roi[~roi_mask]==0)
        count=0
        for batch in store.iter_rows(chunk_rows=256):
            count+=len(batch.values)
        assert count==int(valid.sum())
        result=store.search(features[1,1],k=5,metric="cosine")
        print("shape:",store.shape,"representation:",store.representation)
        print("actual store bytes:",store.storage_bytes,"input FP32 bytes:",features.nbytes,"valid rows:",count)
        print("ROI:",roi.shape,"valid:",int(roi_mask.sum()))
        print("reconstructed-space top5 (y,x):", result.coordinates.tolist())
        if torch_device is not None:
            total=0
            for batch in store.iter_torch_rows(device=torch_device,chunk_rows=256):
                assert batch.values.shape[1]==features.shape[2]
                total+=len(batch.values)
            assert total==count
            print("torch device:",torch_device,"rows:",total)
    if arrays:
        import xarray as xr
        with xr.open_dataset(path,engine="rawfeature",chunks="auto") as ds:
            got=ds.embedding.isel(y=slice(10,25),x=slice(5,25)).compute().values
            assert np.array_equal(got,roi)
            print("Xarray/Dask reconstruction matches ROI")
    print("Synthetic smoke test passed; no claim of original-feature equality.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,help="new store path (do not overwrite)")
    p.add_argument("--arrays",action="store_true")
    p.add_argument("--torch-device",help="e.g. cpu or cuda; optional PyTorch required")
    args=p.parse_args()
    if args.output:
        quickstart(args.output,arrays=args.arrays,torch_device=args.torch_device)
    else:
        with TemporaryDirectory() as tmp:
            quickstart(Path(tmp)/"example.raw",arrays=args.arrays,torch_device=args.torch_device)

if __name__=="__main__":
    main()
