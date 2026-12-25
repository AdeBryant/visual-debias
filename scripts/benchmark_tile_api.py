"""Tiny local CPU timing check for pretrained patch field application."""
import argparse,json,time
from pathlib import Path
import numpy as np
from visual_debias.tile_api import PositionField
from visual_debias.projection import unit_rows

def main(args):
    f=PositionField.load(args.field);x=np.load(args.tile,allow_pickle=False)
    def run(fun):
        for _ in range(5):fun()
        ms=[]
        for _ in range(30):
            t=time.perf_counter();fun();ms.append((time.perf_counter()-t)*1000)
        return {"median_ms":float(np.median(ms)),"p90_ms":float(np.quantile(ms,.9))}
    result={"device":"CPU","tile_shape":f.tile_shape,"channels":f.vectors.shape[1],"field_bytes":f.vectors.nbytes,
            "normalized_raw":run(lambda:unit_rows(x)),
            "field_apply":run(lambda:f.apply(x,encoder_id=f.encoder_id)),
            "scope":"local 30 repeats, actual loaded arrays; no encoder or disk I/O"}
    with Path(args.output).open("x",encoding="utf-8") as out:json.dump(result,out,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("field","tile","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
