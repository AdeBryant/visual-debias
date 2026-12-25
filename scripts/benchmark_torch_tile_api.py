"""Actual preloaded-data CPU/GPU parity and isolated application timing."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from visual_debias.tile_api import PositionField
from visual_debias.torch_adapter import TorchPositionField
def main(args):
    f=PositionField.load(args.field);x=np.load(args.tile,allow_pickle=False)
    expected=f.apply(x,encoder_id=f.encoder_id,strength=1.)
    adapter=TorchPositionField(f,device="cuda");t=torch.from_numpy(x).to("cuda")
    result=adapter.apply(t,encoder_id=f.encoder_id)
    err=float(np.max(np.abs(result.cpu().numpy()-expected)));assert err<1e-6
    def timed(fun):
        for _ in range(5):fun()
        torch.cuda.synchronize();times=[]
        for _ in range(30):
            start=time.perf_counter();fun();torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
        return {"median_ms":float(np.median(times)),"p90_ms":float(np.quantile(times,.9))}
    r={"cuda_device":torch.cuda.get_device_name(),"max_abs_error_vs_numpy":err,
       "gpu_normalized_raw":timed(lambda:torch.nn.functional.normalize(t.float(),dim=-1)),
       "gpu_field_api":timed(lambda:adapter.apply(t,encoder_id=f.encoder_id)),
       "scope":"includes validation, preloaded resident arrays, no encoder/data transfer or disk I/O"}
    with Path(args.output).open("x",encoding="utf-8") as p:json.dump(r,p,indent=2)
    print(json.dumps(r,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("field","tile","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
