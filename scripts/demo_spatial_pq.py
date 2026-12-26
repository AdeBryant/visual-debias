"""No-weight, synthetic API demo. This is not a real-image benchmark."""
from pathlib import Path
import argparse, numpy as np
from visual_debias.spatial_pq import SpatialPQCodec

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--device",default="cpu");a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(19);train=[rng.normal(size=(48,48,32)).astype(np.float32),rng.normal(size=(49,51,32)).astype(np.float32)]
    test=rng.normal(size=(65,67,32)).astype(np.float32)
    codec=SpatialPQCodec.fit(train,rank=16,block_size=8,centroids=32,iterations=5,seed=19,device=a.device)
    codec.save(out/"calibration.npz")
    with codec.encode(test,out/"index",device=a.device) as idx:
        roi=idx.decode_roi(3,4,14,16);np.save(out/"roi.npy",roi,allow_pickle=False)
        q=test[21,24];a=idx.search(q);b=idx.search(q,mode="full")
        np.testing.assert_array_equal(a.coordinates,b.coordinates)
        print("synthetic ROI",roi.shape,"compressed-domain top10",a.coordinates.tolist(),"range bytes",a.read_bytes)
    np.save(out/"queries.npy",test[[21,25,27],[24,31,19]],allow_pickle=False)
if __name__=="__main__":main()

