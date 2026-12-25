"""CLI for precomputed aligned feature tiles. No model weights/downloads."""
import argparse,json
from pathlib import Path
import numpy as np
from .tile_api import FeatureScene,PositionField,TileCalibrator,apply_scene,audit_scene,mosaic_scene

def _read_npy(root,rel):
    p=(root/rel).resolve()
    if not p.is_relative_to(root) or p.suffix.lower()!=".npy":raise ValueError("Array file must be a .npy inside manifest directory")
    return np.load(p,allow_pickle=False)

def read_manifest(path):
    p=Path(path).resolve();root=p.parent;data=json.loads(p.read_text(encoding="utf-8"))
    encoder=data["encoder_id"];shape=tuple(data["tile_shape"]);scenes=[]
    ids=set()
    for s in data["scenes"]:
        if s["id"] in ids:raise ValueError("Duplicate scene ID")
        ids.add(s["id"]);tiles={}
        for a in s["tiles"]:
            origin=tuple(a["origin"])
            if origin in tiles:raise ValueError("Duplicate tile")
            tiles[origin]=_read_npy(root,a["features"])
        valid=None if "valid" not in s else _read_npy(root,s["valid"])
        scenes.append(FeatureScene(s["id"],tuple(s["canvas_shape"]),shape,tiles,valid))
    if not scenes:raise ValueError("No scenes")
    return encoder,shape,scenes

def _write_json(path,v):
    with Path(path).open("x",encoding="utf-8") as f:json.dump(v,f,indent=2,allow_nan=False)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest="command",required=True)
    for cmd in ("calibrate","audit","stitch"):
        q=sp.add_parser(cmd);q.add_argument("--manifest",required=True);q.add_argument("--output",required=True)
        if cmd!="calibrate":
            q.add_argument("--field",required=True);q.add_argument("--strength",type=float,default=1.)
        if cmd=="audit":
            q.add_argument("--allow-calibration-scene",action="store_true");q.add_argument("--retrieval-queries",type=int,default=0,help="Max deterministic queries per directed overlap, 0 disables retrieval")
        if cmd=="stitch":q.add_argument("--taper",action="store_true")
    q=sp.add_parser("apply");q.add_argument("--field",required=True);q.add_argument("--features",required=True)
    q.add_argument("--encoder-id",required=True);q.add_argument("--strength",type=float,default=1.);q.add_argument("--output",required=True)
    args=p.parse_args(argv)
    if args.command=="apply":
        f=PositionField.load(args.field);x=np.load(args.features,allow_pickle=False)
        y=f.apply(x,encoder_id=args.encoder_id,strength=args.strength)
        with Path(args.output).open("xb") as g:np.save(g,y,allow_pickle=False)
        return
    encoder,shape,scenes=read_manifest(args.manifest)
    if args.command=="calibrate":
        c=TileCalibrator(encoder,shape)
        for s in scenes:c.add(s)
        c.fit().save(args.output)
    else:
        f=PositionField.load(args.field)
        if args.command=="audit":
            _write_json(args.output,[audit_scene(s,f,encoder_id=encoder,strength=args.strength,
                                                 allow_calibration_scene=args.allow_calibration_scene,retrieval_queries=args.retrieval_queries) for s in scenes])
        else:
            if len(scenes)!=1:raise ValueError("Stitch takes exactly one scene")
            x,valid=mosaic_scene(apply_scene(scenes[0],f,encoder_id=encoder,strength=args.strength),taper=args.taper)
            with Path(args.output).open("xb") as g:np.savez_compressed(g,features=x,valid=valid)

if __name__=="__main__":main()
