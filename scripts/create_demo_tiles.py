"""Generate a small synthetic two-scene CLI example, no model/data downloads."""
import argparse
import json
from pathlib import Path
import numpy as np
from visual_debias.tile_demo import mock

def write_demo(output):
    root=Path(output)
    root.mkdir(parents=True,exist_ok=False)
    for label,seed in (("calibration",1),("independent",2)):
        scene=mock(label,seed)
        tiles=[]
        for i,(origin,z) in enumerate(sorted(scene.tiles.items())):
            name=f"{label}_{i:02d}.npy"
            with (root/name).open("xb") as f:
                np.save(f,z.astype(np.float32),allow_pickle=False)
            tiles.append({"origin":list(origin),"features":name})
        manifest={"encoder_id":"synthetic-encoder-v1","tile_shape":[4,4],
                  "scenes":[{"id":label,"canvas_shape":[7,7],"tiles":tiles}]}
        with (root/f"{label}.json").open("x",encoding="utf-8") as f:
            json.dump(manifest,f,indent=2)
    return root

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,help="A new directory; no overwrite")
    args=p.parse_args()
    root=write_demo(args.output)
    print("Synthetic demo manifests:",root/"calibration.json",root/"independent.json")

if __name__=="__main__":main()
