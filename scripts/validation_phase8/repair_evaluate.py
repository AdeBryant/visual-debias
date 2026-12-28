"""Await at most 15 minutes for the frozen supplement, then run its evaluation."""
from pathlib import Path
import sys,os,json,time,hashlib
ROOT=Path(os.environ["VISUAL_DEBIAS_PHASE8_ROOT"]).resolve();DATA=ROOT/"slide-repair-data"
sel=json.loads((DATA/"selection.json").read_text())["chosen"]
deadline=time.monotonic()+900
while not all((DATA/(r["name"]+".tif")).exists() for r in sel):
 if time.monotonic()>deadline:raise RuntimeError("bounded wait for selected WSI downloads expired")
 time.sleep(10)
for r in sel:
 p=DATA/(r["name"]+".tif")
 with p.open("rb") as f:assert hashlib.file_digest(f,"md5").hexdigest()==r["md5"]
import probe_heldout as h
h.slide.DATA=DATA;h.slide.TEST=[r["name"] for r in sel]
old_write=h.write
def write(path,obj):
 if Path(path).name=="slide-heldout.json":path=ROOT/"slide-heldout-repair.json"
 old_write(path,obj)
h.write=write
h.slide_test()
# Keep initial output intact. Verify actual release candidate after supplemental native extraction.
import production_probe as prod
prod.slide_api()


