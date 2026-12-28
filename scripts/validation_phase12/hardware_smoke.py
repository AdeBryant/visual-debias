"""Portable hardware correctness smoke test. No weights, data downloads or paid access."""
import argparse
import json
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
from visual_debias import write_raw_features, open_feature_array

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cuda")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested accelerator unavailable; CPU fallback prohibited")
    if device.type=="meta":
        raise RuntimeError("real device required")
    rng=np.random.default_rng(20261228);torch.set_num_threads(4)
    out={"torch":torch.__version__,"device":str(device),"device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else str(device),"runtime_cuda_attribute":torch.version.cuda,"cases":[]}
    # PyTorch's cuda namespace alone does not authenticate vendor hardware.
    def sync():
        if device.type=="cuda":torch.cuda.synchronize(device)
    with tempfile.TemporaryDirectory() as tmp:
        for bits in (4,8):
            for dim in (63,64,129,384):
                x=rng.normal(size=(77,83,dim)).astype(np.float32);x[0,0]=0
                mask=rng.random((77,83))>.2;mask[0,0]=True
                path=Path(tmp)/f"b{bits}-d{dim}"
                write_raw_features(path,x,bits=bits,valid=mask)
                with open_feature_array(path) as r:
                    t=time.perf_counter();count=0
                    for a,b in zip(r.iter_rows(chunk_rows=527),r.iter_torch_rows(device=device,chunk_rows=527),strict=True):
                        if not (b.values.device.type==device.type and b.values.dtype==torch.float32 and np.array_equal(a.coordinates,b.coordinates) and np.array_equal(a.values,b.values.cpu().numpy())):
                            raise RuntimeError("reconstructed values/coordinates differ")
                        count+=len(a.values)
                    sync()
                    out["cases"].append({"bits":bits,"dim":dim,"rows":count,"exact":True,"paired_check_s":time.perf_counter()-t})
    args.output.write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    main()

