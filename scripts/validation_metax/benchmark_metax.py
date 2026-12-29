"""Synthetic same-code ingestion benchmark; no model training or external data."""
import argparse,json,time,statistics
from pathlib import Path
import tempfile
import numpy as np
import torch
from visual_debias import open_feature_array, write_raw_features
p=argparse.ArgumentParser()
p.add_argument("--output",type=Path,required=True)
p.add_argument("--side",type=int,default=512)
p.add_argument("--chunk-rows",type=int,default=32768)
p.add_argument("--repeats",type=int,default=5)
args=p.parse_args()
assert torch.cuda.is_available(), "accelerator required; no CPU fallback"
torch.set_num_threads(4)
device=torch.device("cuda")
sync=torch.cuda.synchronize
rng=np.random.default_rng(20261229)
x=rng.standard_normal((args.side,args.side,384),dtype=np.float32)
x[0,0]=0
result={"torch":str(torch.__version__),"device":torch.cuda.get_device_name(0),
        "python":__import__("sys").version,"numpy":np.__version__,
        "workload":"synthetic dense 384D standard-normal features; warm local file; no model performance or network claim",
        "shape":list(x.shape),"chunk_rows":args.chunk_rows,"repeats":args.repeats,"cases":[]}
with tempfile.TemporaryDirectory(dir=str(args.output.resolve().parent)) as td:
    for bits in (4,8):
        path=Path(td)/f"raw{bits}"
        write_raw_features(path,x,bits=bits)
        def parity():
            n=0
            with open_feature_array(path) as a:
                for cpu,gpu in zip(a.iter_rows(chunk_rows=args.chunk_rows),a.iter_torch_rows(device=device,chunk_rows=args.chunk_rows),strict=True):
                    assert gpu.values.is_cuda and gpu.values.dtype==torch.float32
                    assert np.array_equal(cpu.coordinates,gpu.coordinates)
                    assert np.array_equal(cpu.values,gpu.values.cpu().numpy())
                    n+=len(cpu.values)
            return n
        rows=parity()
        def measure(mode):
            torch.cuda.reset_peak_memory_stats()
            sync();start=time.perf_counter();n=0
            with open_feature_array(path) as a:
                if mode=="cpu_decode_upload":
                    for batch in a.iter_rows(chunk_rows=args.chunk_rows):
                        v=torch.from_numpy(batch.values).to(device);sync();n+=len(v)
                else:
                    for batch in a.iter_torch_rows(device=device,chunk_rows=args.chunk_rows):
                        v=batch.values;sync();n+=len(v)
            sync()
            return {"seconds":time.perf_counter()-start,"rows":n,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved()}
        modes=("cpu_decode_upload","device_decode")
        results={k:[] for k in modes}
        for k in modes: measure(k)
        for r in range(args.repeats):
            for k in (modes if r%2==0 else tuple(reversed(modes))):
                q=measure(k);assert q["rows"]==rows;results[k].append(q);print(bits,k,q,flush=True)
        med={k:statistics.median(vv["seconds"] for vv in v) for k,v in results.items()}
        result["cases"].append({"bits":bits,"rows":rows,"exact_same_code":True,"stored_bytes":sum(f.stat().st_size for f in path.iterdir()),"measurements":results,"median_seconds":med,"speedup":med["cpu_decode_upload"]/med["device_decode"]})
args.output.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
