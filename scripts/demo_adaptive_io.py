"""Create deterministic synthetic indices for planner plumbing, not real-data evidence."""
from pathlib import Path
import argparse
import numpy as np
from visual_debias import SpatialPQCodec,SpatialPQCollection
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True,type=Path);a=p.parse_args(argv)
    a.output.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(51)
    centers=rng.normal(size=(64,64)).astype(np.float32);centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    def field(h,w):
        y,x=np.indices((h,w));ids=(y//16*13+x//16*5)%64
        return centers[ids]+.025*rng.normal(size=(h,w,64)).astype(np.float32)
    train=field(96,96);c=SpatialPQCodec.fit([train],rank=32,block_size=16,centroids=64,samples_per_map=2000,iterations=4)
    for name,h,w in [('small',24,28),('large',512,512)]:
        f=field(h,w)
        with c.encode(f,a.output/name):pass
        q=np.stack([centers[3],centers[25],rng.normal(size=64),f[h//2,w//2],centers[55],rng.normal(size=64)]).astype(np.float32)
        np.save(a.output/(name+'-queries.npy'),q)
    SpatialPQCollection.pack({"small":a.output/"small","large":a.output/"large"},a.output/"collection")
    print(a.output)
    return 0
if __name__=="__main__":raise SystemExit(main())
