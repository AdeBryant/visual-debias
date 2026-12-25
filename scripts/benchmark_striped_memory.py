"""CPU aggregation-only memory/time diagnostic with synthetic shared tile input."""
import argparse, json, resource, time
import tempfile
from pathlib import Path
import numpy as np
from visual_debias.tile_api import FeatureScene, PositionField, apply_scene, mosaic_scene
from visual_debias.striped_mosaic import iter_mosaic_stripes

def run(size, mode, stripe):
    rng=np.random.default_rng(22)
    h=w=48; C=768; step=32
    origins=sorted(set(range(0,size-h+1,step))|{size-h})
    raw=rng.standard_normal((h,w,C),dtype=np.float32)
    field=PositionField(.001*rng.normal(size=(h*w,C)),(h,w),"synthetic",("fit",),{})
    # Shared input isolates output/normalization buffers instead of accounting
    # for distinct source file pages. This is not DINO inference or field fitting.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"tile.npy";np.save(p,raw,allow_pickle=False);del raw
        tile=np.load(p,mmap_mode="r",allow_pickle=False)
        scene=FeatureScene("synthetic",(size,size),(h,w),{(y,x):tile for y in origins for x in origins})
        start=time.perf_counter();pre=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if mode=="dense":
            chunks=[(0,*mosaic_scene(apply_scene(scene,field,encoder_id="synthetic"),taper=True))]
        else:
            chunks=iter_mosaic_stripes(scene,field=field,encoder_id="synthetic",taper=True,stripe_rows=stripe)
        coverage=0; norm_error=0.; total=0.
        for y,a,m in chunks:
            coverage+=int(m.sum())
            total+=float(a.sum(dtype=np.float64))
            # check norms using einsum rather than allocating gathered canvas
            q=np.einsum("ijk,ijk->ij",a,a)
            norm_error=max(norm_error,float(np.max(np.abs(q[m]-1.))))
        elapsed=time.perf_counter()-start;peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"mode":mode,"canvas":[size,size],"tile":[h,w],"channels":C,"tiles":len(origins)**2,"stripe_rows":stripe,
            "seconds":elapsed,"peak_rss_mib":peak/1024,"pre_peak_rss_mib":pre/1024,
            "covered":coverage,"sum":total,"max_squared_norm_error":norm_error}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--size",type=int,required=True);p.add_argument("--mode",choices=("dense","striped"),required=True);p.add_argument("--stripe",type=int,default=16)
    a=p.parse_args()
    if a.size<48:raise ValueError("size must be >=48")
    print(json.dumps(run(a.size,a.mode,a.stripe),allow_nan=False))
