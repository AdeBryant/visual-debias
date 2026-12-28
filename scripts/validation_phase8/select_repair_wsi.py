import os,requests,xml.etree.ElementTree as ET, json, hashlib
from pathlib import Path
from shapely.geometry import Polygon
from shapely.ops import unary_union
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(os.environ["VISUAL_DEBIAS_PHASE8_ROOT"]).resolve(); DEST=ROOT/"slide-repair-data"; DEST.mkdir(parents=True,exist_ok=True)
BASE="https://camelyon-dataset.s3.us-west-2.amazonaws.com"
PREFIX="CAMELYON16/"
def get(url,**kw):
 r=requests.get(url,timeout=(15,60),**kw);r.raise_for_status();return r
def ls(prefix):
 r=get(BASE,params={"list-type":"2","prefix":PREFIX+prefix})
 root=ET.fromstring(r.content);return {x.find("{*}Key").text:int(x.find("{*}Size").text) for x in root.findall("{*}Contents")}
images=ls("images/test_");anns=ls("annotations/test_")
md5file=get(BASE+"/"+PREFIX+"checksums.md5").text
(DEST/"checksums.md5").write_text(md5file,encoding="utf-8")
md5={}
for line in md5file.splitlines():
 a=line.split(maxsplit=1)
 if len(a)==2:md5[Path(a[1].lstrip("*")).name]=a[0]
inventory=[]
for key,sz in sorted(images.items(),key=lambda x:(x[1],x[0])):
 name=Path(key).stem;xml=PREFIX+"annotations/"+name+".xml"
 if xml in anns and name not in ("test_065","test_046") and sz<=2_000_000_000:
  inventory.append((name,key,xml,sz))
def inspect(item):
 name,key,xml,sz=item
 raw=get(BASE+"/"+xml).content
 assert hashlib.md5(raw).hexdigest()==md5[name+".xml"]
 (DEST/(name+".xml")).write_bytes(raw)
 p=[];n=[]
 for a in ET.fromstring(raw).findall(".//Annotation"):
  xy=[(float(c.attrib["X"]),float(c.attrib["Y"])) for c in sorted(a.findall(".//Coordinate"),key=lambda z:int(z.attrib["Order"]))]
  if len(xy)<3:continue
  g=Polygon(xy)
  if not g.is_valid:g=g.buffer(0)
  part=a.attrib.get("PartOfGroup","").lower()
  if part in ("tumor","_0","_1","metastasis","macro","micro"):p.append(g)
  elif part in ("normal","_2","exclude","exclusion","negative"):n.append(g)
  else:raise RuntimeError(part)
 g=unary_union(p)
 if n:g=g.difference(unary_union(n))
 return {"name":name,"key":key,"xml":xml,"bytes":sz,"annotation_area":float(g.area),"tile_equivalents":float(g.area/(565**2)),"md5":md5[name+".tif"]}
# Rule frozen before alternate slides are encoded: pick first two by original TIFF size,
# among annotated test slides with polygon area >= 30 native tile areas, <=2GB each.
# If either is QC excluded, report no classification validation rather than search endlessly.
with ThreadPoolExecutor(max_workers=4) as pool:
 rows=list(pool.map(inspect,inventory))
chosen=[x for x in rows if x["tile_equivalents"]>=30][:2]
(DEST/"selection.json").write_text(json.dumps({"rule":"first two by original TIFF bytes, official test XML positive area >=30 * 565^2, excluded prior two, TIFF<=2GB; no feature metrics used", "inventory":rows,"chosen":chosen},indent=2),encoding="utf-8")
print("SELECTED",chosen,flush=True)
# Use range_repair_wsi.py to download the frozen selection.
