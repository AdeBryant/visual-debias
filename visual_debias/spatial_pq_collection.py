"""Portable shared-dictionary collection for multiple SpatialPQ indices.

No change in compressed vectors or code bytes. Shared dictionary is explicit;
no symlinks, hardlinks, hidden feature sidecars, or external path references.
"""
from pathlib import Path
import json,re,shutil
from .spatial_pq import SpatialPQIndex,_sha
_DICT=("basis.npy","books.npy")
_CONTENT=("anchors.npy","prefix.npy","suffix.npy","bounds.npy")
def _name(s):
    if not isinstance(s,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}",s):raise ValueError("invalid scene name")
    return s
def _child(parent,name):
    p=parent/name
    if parent.resolve() not in p.resolve().parents:raise ValueError("scene path escapes collection")
    return p
class SpatialPQCollection:
    def __init__(self,path,manifest,verify):
        self.path=Path(path);self.manifest=manifest;self.verify=verify
    @classmethod
    def pack(cls,items,path):
        """Copy self-contained indices into a new self-contained collection.
        All indices must use byte-identical dictionaries. No overwrite.
        Original indices remain untouched.
        """
        if not items:raise ValueError("empty collection")
        dest=Path(path)
        for name in items:_name(name)
        if dest.exists():raise FileExistsError(dest)
        # Validate each original before creating output; preserve all code bytes.
        common=None
        for name,src in items.items():
            with SpatialPQIndex.open(src) as idx:
                if idx.manifest.get("shared_dictionary",False):raise ValueError("pack requires self-contained source index")
                hashes={n:idx.manifest["files"][n] for n in _DICT}
                if common is None:common=hashes
                elif hashes!=common:raise ValueError("calibration dictionaries differ")
        dest.mkdir(parents=True,exist_ok=False);dictionary=dest/"dictionary";dictionary.mkdir();scenes=dest/"scenes";scenes.mkdir()
        first=Path(next(iter(items.values())))
        for n in _DICT:
            shutil.copyfile(first/n,dictionary/n)
            if _sha(dictionary/n)!=common[n]["sha256"]:raise IOError("dictionary copy checksum mismatch")
        metadata={}
        for name,src in items.items():
            src=Path(src);out=scenes/name;out.mkdir()
            with SpatialPQIndex.open(src) as idx:
                m=dict(idx.manifest);m["shared_dictionary"]=True
                for f in _CONTENT:
                    shutil.copyfile(src/f,out/f)
                    if _sha(out/f)!=m["files"][f]["sha256"]:raise IOError("component copy mismatch")
                with (out/"index.json").open("x",encoding="utf-8") as fh:json.dump(m,fh,indent=2,sort_keys=True)
                metadata[name]={"manifest_sha256":_sha(out/"index.json")}
        doc={"format":"visual-debias-spatial-pq-collection","version":1,"dictionary":common,"scenes":metadata}
        with (dest/"collection.json").open("x",encoding="utf-8") as f:json.dump(doc,f,indent=2,sort_keys=True)
        return cls.open(dest)
    @classmethod
    def open(cls,path,*,verify=True):
        p=Path(path);m=json.loads((p/"collection.json").read_text(encoding="utf-8"))
        if m.get("format")!="visual-debias-spatial-pq-collection" or m.get("version")!=1:raise ValueError("invalid/incomplete collection")
        dic=_child(p,"dictionary");scenes=_child(p,"scenes")
        if set(m.get("dictionary",{}))!=set(_DICT) or not m.get("scenes"):raise ValueError("invalid collection manifest")
        for n,rec in m["dictionary"].items():
            f=_child(dic,n)
            if not f.is_file() or f.stat().st_size!=rec["bytes"] or (verify and _sha(f)!=rec["sha256"]):raise ValueError("dictionary integrity error")
        for name,rec in m["scenes"].items():
            q=_child(scenes,_name(name))
            if not (q/"index.json").is_file() or (verify and _sha(q/"index.json")!=rec["manifest_sha256"]):raise ValueError("scene integrity error")
        return cls(p,m,verify)
    @property
    def names(self):return tuple(self.manifest["scenes"])
    @property
    def storage_bytes(self):
        return sum(p.stat().st_size for p in self.path.rglob("*") if p.is_file())
    def open_index(self,name,*,roi_only=False):
        name=_name(name)
        if name not in self.manifest["scenes"]:raise KeyError(name)
        q=_child(self.path/"scenes",name);dic=_child(self.path,"dictionary")
        return SpatialPQIndex.open(q,verify=self.verify,dictionary_dir=dic,roi_only=roi_only)

