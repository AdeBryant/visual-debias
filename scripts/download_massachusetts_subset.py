"""Explicitly fetch the exact Massachusetts Buildings experimental subset.

Images are provided by the original author for research, not bundled here.
Test split is never downloaded by default.
"""
import argparse,hashlib,json
from pathlib import Path
from urllib.request import urlopen

BASE="https://www.cs.toronto.edu/~vmnih/data/mass_buildings"
def main(args):
    m=json.loads(Path(args.manifest).read_text(encoding="utf-8"));out=Path(args.output);out.mkdir(exist_ok=True)
    for split in args.split:
        for id in m["validation" if split=="valid" else split]:
            for kind,ext in (("sat","tiff"),("map","tif")):
                filename=f"{split}_{kind}_{id}.{ext}";target=out/filename;expected=m["hashes"][filename]
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError(f"Existing file checksum mismatch: {filename}")
                    continue
                url=f"{BASE}/{split}/{kind}/{id}.{ext}"
                with urlopen(url,timeout=60) as r:
                    data=r.read(20_000_001)
                if len(data)>20_000_000 or hashlib.sha256(data).hexdigest()!=expected:raise ValueError(f"Source file checksum mismatch: {filename}")
                with target.open("xb") as f:f.write(data)
                print(filename,len(data),expected,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",default="benchmarks/aerial_test_v1.json");p.add_argument("--output",required=True)
    p.add_argument("--split",nargs="+",choices=("train","valid","test"),default=["train","valid"])
    main(p.parse_args())
