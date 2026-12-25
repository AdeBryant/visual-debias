"""Synthetic no-weight tile consistency demo (not an empirical benchmark)."""
import json
import numpy as np
from .tile_api import FeatureScene,TileCalibrator,audit_scene

def mock(id,seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(7,7,5));x/=np.linalg.norm(x,axis=-1,keepdims=True)
    truth=np.concatenate([x,np.zeros((7,7,1))],2);y,z=np.mgrid[:4,:4]
    b=np.zeros((4,4,6));b[:,:,5]=.6*((y+z)%2*2-1)
    tiles={(i,j):(truth[i:i+4,j:j+4]+b)/np.sqrt(1+.36) for i in (0,2,3) for j in (0,2,3)}
    return FeatureScene(id,(7,7),(4,4),tiles)

def main():
    c=TileCalibrator("synthetic-encoder-v1",(4,4));c.add(mock("calibration",1));f=c.fit()
    r=audit_scene(mock("independent-example",2),f,encoder_id="synthetic-encoder-v1",retrieval_queries=8)
    print(json.dumps({"evidence":"synthetic_only","field":f.stats,"audit":r},indent=2))

if __name__=="__main__":main()
