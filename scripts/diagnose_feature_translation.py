"""Post-hoc feature-only integer translation diagnostic; existing aerial cohort, not independent.
Four native 768px crops per scene. No overlap region, tile origins or labels enter matching.
Same descriptors, reciprocal-NN voting, all shifts, fixed acceptance gate for every method.
"""
import argparse, hashlib, json, sys, time
from itertools import combinations, product
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import field_rms,match_field_rms,correct_field
from visual_debias.tile_api import PositionField
from scripts.probe_tile_consistency import TRAIN,VALID,TEST,G,T,P,SIZE,C,CAL,SEED

def main(a):
    start=time.perf_counter()
    out=Path(a.output)
    if out.exists(): raise FileExistsError(out)
    stats=json.loads(Path(a.prior).read_text())
    w=Path(a.weights)
    assert hashlib.sha256(w.read_bytes()).hexdigest()=="73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
    sys.path.insert(0,str(Path(a.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vitb16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vitb16(pretrained=False)
    model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode(): f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C)).astype(np.float32)
    def read(split,id):
        p=Path(a.data)/f"{split}_sat_{id}.tiff"
        assert hashlib.sha256(p.read_bytes()).hexdigest()==stats["hashes"][p.name]
        with Image.open(p) as im: rgb=np.asarray(im)[:SIZE,:SIZE].copy()
        valid=((rgb==255).all(2).reshape(G,P,G,P).mean((1,3))<.99)
        return rgb,valid
    field=PositionField.load(a.field).vectors.reshape(T*T,C)
    assert np.isclose(field_rms(field),stats["field_rms"]["graph"],atol=1e-7)
    native=np.zeros((T*T,C)); counts=np.zeros(T*T)
    for id in TRAIN:
        rgb,valid=read("train",id)
        for y,x in CAL:
            v=valid[y:y+T,x:x+T].ravel()
            f=encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P])
            native[v]+=f[v];counts[v]+=1
    assert (counts>0).all()
    bfd=native/counts[:,None];bfd-=bfd.mean(0)
    bfd=match_field_rms(bfd,field)
    blank=fit_blank_basis(encode(np.zeros((T*P,T*P,3),np.uint8)),20).vectors
    modes=("raw","blank","matched_bfd","graph")
    def variants(f):
        return {"raw":f,"blank":unit_rows(f-(f@blank)@blank.T).astype(np.float32),"matched_bfd":correct_field(f,bfd).astype(np.float32),"graph":correct_field(f,field).astype(np.float32)}
    coords=np.stack(np.divmod(np.arange(T*T),T),1)
    def vote(x,z,vx,vz):
        # Only per-tile valid masks; no prior on overlap or offset.
        ix=np.flatnonzero(vx);iz=np.flatnonzero(vz)
        if not len(ix) or not len(iz): return {"pred":None,"peak":0,"second":0,"accepted":False,"reciprocal":0}
        X=torch.from_numpy(x[ix]).cuda();Z=torch.from_numpy(z[iz]).cuda()
        s=X@Z.T
        j=s.argmax(1);i=s.argmax(0)
        ii=torch.arange(len(ix),device=s.device)
        keep=(i[j]==ii).cpu().numpy()
        src=ix[keep];dst=iz[j.cpu().numpy()[keep]]
        if not len(src): return {"pred":None,"peak":0,"second":0,"accepted":False,"reciprocal":0}
        d=coords[src]-coords[dst]
        h=np.bincount((d[:,0]+T-1)*(2*T-1)+(d[:,1]+T-1),minlength=(2*T-1)**2)
        best=int(h.argmax()); p=int(h[best]);h[best]=0;q=int(h.max())
        pred=[best//(2*T-1)-(T-1),best%(2*T-1)-(T-1)]
        return {"pred":pred,"peak":p,"second":q,"accepted":p>=4 and p>=2*max(q,1),"reciprocal":len(src)}
    cases={}; negatives={}; prev=None
    origins=tuple(product((0,45),repeat=2))
    for id in TEST:
        rgb,valid=read("test",id)
        tiles={}
        for y,x in origins:
            tile=rgb[y*P:(y+T)*P,x*P:(x+T)*P]
            # All methods see identical cached embeddings and masks.
            tiles[y,x]=(variants(encode(tile)),valid[y:y+T,x:x+T].ravel())
        rec={}
        for o1,o2 in combinations(origins,2):
            f,v=tiles[o1];g,w=tiles[o2]
            gt=[o2[0]-o1[0],o2[1]-o1[1]]
            k=str(o1)+":"+str(o2)
            rec[k]={"truth":gt,"axis":"diagonal" if all(gt) else "edge","variants":{m:vote(f[m],g[m],v,w) for m in modes}}
        cases[id]=rec
        if prev is not None:
            pid,(g,w)=prev
            f,v=tiles[0,0]
            negatives[pid+":"+id]={m:vote(g[m],f[m],w,v) for m in modes}
        prev=(id,tiles[0,0])
        print(id,{m:sum(z["variants"][m]["pred"]==z["truth"] for z in rec.values()) for m in modes},flush=True)
    result={"evidence":"post-hoc real aerial feature-only translation diagnostic, no new independent test","gate":"peak>=4 and peak>=2*max(second,1); fixed before evaluation","modes":modes,"cases":cases,"negatives":negatives,"elapsed_s":time.perf_counter()-start}
    for m in modes:
        print(m, {axis: { "n":sum(z["axis"]==axis for r in cases.values() for z in r.values()),"exact":sum(z["axis"]==axis and z["variants"][m]["pred"]==z["truth"] for r in cases.values() for z in r.values()),"accepted_exact":sum(z["axis"]==axis and z["variants"][m]["pred"]==z["truth"] and z["variants"][m]["accepted"] for r in cases.values() for z in r.values()),"accepted_wrong":sum(z["axis"]==axis and z["variants"][m]["pred"]!=z["truth"] and z["variants"][m]["accepted"] for r in cases.values() for z in r.values())} for axis in ("edge","diagonal")},"accepted_negative",sum(z[m]["accepted"] for z in negatives.values()),flush=True)
    with out.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for f in ("prior","data","field","weights","dinov3-repo","output"):p.add_argument("--"+f,required=True)
    main(p.parse_args())
