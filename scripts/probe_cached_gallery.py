"""Development-only multi-tile cached-gallery diagnostic (DINOv3-B).
Thresholds use calibration/train scenes, four previously inspected validation
scenes are diagnostic, not fresh independent confirmation. No test images.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
from itertools import product
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_cdt
import torch
from visual_debias.gallery_metrics import score_gallery,choose_threshold,summarize
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import field_rms,match_field_rms,correct_field
from visual_debias.tile_api import PositionField
from scripts.probe_tile_consistency import TRAIN,VALID,G,T,P,SIZE,C,CAL,SEED
MODES=("raw","blank","matched_mean","graph")
ORIGINS=tuple(product((0,45),repeat=2))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pick(indices,n):
    return indices[np.linspace(0,len(indices)-1,min(n,len(indices)),dtype=int)] if len(indices) else indices
def packed(keys):
    return (keys[:,0]*G+keys[:,1])*G+keys[:,2]
def main(a):
    start=time.perf_counter();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    prior=json.loads(Path(a.prior).read_text());dev_prior=json.loads(Path(a.dev_prior).read_text())
    w=Path(a.weights);assert sha(w)=="73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
    sys.path.insert(0,str(Path(a.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vitb16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vitb16(pretrained=False)
    model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        assert rgb.shape==(T*P,T*P,3)
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C)).astype(np.float32)
    hashes={}
    def read(split,id):
        p=Path(a.data)/f"{split}_sat_{id}.tiff";digest=sha(p)
        assert digest==(prior if split=="train" else dev_prior)["hashes"][p.name]
        hashes[p.name]=digest
        with Image.open(p) as im:rgb=np.asarray(im)[:SIZE,:SIZE].copy()
        valid=((rgb==255).all(2).reshape(G,P,G,P).mean((1,3))<.99)
        return rgb,valid
    field=PositionField.load(a.field).vectors.reshape(T*T,C)
    assert np.isclose(field_rms(field),prior["field_rms"]["graph"],atol=1e-7)
    native=np.zeros((T*T,C));counts=np.zeros(T*T);raw_cache={}
    for id in TRAIN:
        rgb,valid=read("train",id);raw_cache[id]={}
        for y,x in CAL:
            z=encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P]);v=valid[y:y+T,x:x+T].ravel()
            native[v]+=z[v];counts[v]+=1
            if (y,x) in ORIGINS:raw_cache[id][y,x]=(z,v)
    assert (counts>0).all()
    pos=native/counts[:,None];pos-=pos.mean(0);matched=match_field_rms(pos,field)
    blank=fit_blank_basis(encode(np.zeros((T*P,T*P,3),np.uint8)),20).vectors
    def variants(z):
        return {"raw":z,"blank":unit_rows(z-(z@blank)@blank.T).astype(np.float32),
        "matched_mean":correct_field(z,matched).astype(np.float32),"graph":correct_field(z,field).astype(np.float32)}
    for id in VALID:
        rgb,valid=read("valid",id);raw_cache[id]={}
        for y,x in ORIGINS:
            raw_cache[id][y,x]=(encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P]),valid[y:y+T,x:x+T].ravel())
    del model
    torch.cuda.empty_cache()
    index={id:i for i,id in enumerate(TRAIN+VALID)}
    cache={}
    for id,tiles in raw_cache.items():
        cache[id]={}
        for (y,x),(z,v) in tiles.items():
            rr,cc=np.divmod(np.flatnonzero(v),T)
            keys=np.column_stack((np.full(len(rr),index[id]),rr+y,cc+x))
            cache[id][y,x]=(keys,{m:f[v] for m,f in variants(z).items()})
    del raw_cache
    def collect(cohort):
        records={};resources={}
        for i,id in enumerate(cohort):
            distractor=cohort[(i+1)%len(cohort)]
            absent=cohort[(i+2)%len(cohort)]
            assert len({id,distractor,absent})==3
            by={m:{s:[] for s in ("small","large")} for m in MODES}
            roles=[];counts_gallery=[];skipped=[]
            for y,x in ORIGINS:
                query_origin=(y,x);primary=(y,45-x)
                qk,qf=cache[id][query_origin]
                ak,af=cache[absent][query_origin]
                ordered=[(id,primary)]+[(id,o) for o in ORIGINS if o not in (query_origin,primary)]+[(distractor,o) for o in ORIGINS]
                assert (id,query_origin) not in ordered and all(j!=absent for j,o in ordered)
                entries=[cache[j][o] for j,o in ordered]
                gk=np.concatenate([k for k,f in entries]);n_small=len(entries[0][0])
                if not n_small or len(gk)<=n_small:
                    skipped.append({"origin":query_origin,"reason":"empty candidate gallery"});continue
                positive=np.flatnonzero(np.isin(packed(qk),packed(gk[:n_small])))
                absent_idx=np.flatnonzero(~np.isin(packed(qk),packed(gk)))
                union=np.zeros((G,G),bool);same=gk[gk[:,0]==index[id]];union[same[:,1],same[:,2]]=True
                dist=distance_transform_cdt(~union,metric="taxicab")
                near=pick(absent_idx[dist[qk[absent_idx,1],qk[absent_idx,2]]<=4],64)
                far=pick(absent_idx[dist[qk[absent_idx,1],qk[absent_idx,2]]>4],64)
                cross=pick(np.arange(len(ak)),128)
                chosen=np.concatenate((positive,near,far))
                keys=np.concatenate((qk[chosen],ak[cross]))
                role=np.concatenate(tuple(np.full(len(j),k,int) for k,j in enumerate((positive,near,far,cross))))
                if not len(positive) or not len(near) or not len(far) or not len(cross):
                    skipped.append({"origin":query_origin,"reason":"empty query group","counts":[len(positive),len(near),len(far),len(cross)]});continue
                roles.append(role)
                counts_gallery.append((n_small,len(gk),len(keys)))
                for m in MODES:
                    Q=np.concatenate((qf[m][chosen],af[m][cross]))
                    gallery=np.concatenate([f[m] for k,f in entries])
                    with torch.inference_mode():
                        scores=(torch.from_numpy(Q).cuda()@torch.from_numpy(gallery).cuda().T).cpu().numpy()
                    little=score_gallery(scores[:,:n_small],keys,gk[:n_small])
                    large=score_gallery(scores,keys,gk)
                    assert np.array_equal(little["ntrue"]>0,role==0)
                    assert np.array_equal(large["ntrue"]>0,role==0)
                    assert np.all(large["top"]>=little["top"])
                    by[m]["small"].append(little);by[m]["large"].append(large)
            if not roles:raise ValueError("No feasible query orientations: "+id)
            records[id]={"roles":np.concatenate(roles),"variants":{m:{s:{k:np.concatenate([v[k] for v in vs]) for k in vs[0]} for s,vs in per.items()} for m,per in by.items()}}
            resources[id]={"gallery_small":[int(z[0]) for z in counts_gallery],"gallery_large":[int(z[1]) for z in counts_gallery],"queries":[int(z[2]) for z in counts_gallery],"skipped":skipped}
            print("completed",id,resources[id],flush=True)
        return records,resources
    training,train_resources=collect(TRAIN)
    thresholds={m:choose_threshold([np.concatenate([r["variants"][m]["large"]["top"][r["roles"]==g] for r in training.values()]) for g in (1,2,3)],.05) for m in MODES}
    print("thresholds",thresholds,flush=True)
    dev,dev_resources=collect(VALID)
    def report(cohort):
        by={id:{m:{s:summarize(v,r["roles"],thresholds[m]) for s,v in per.items()} for m,per in r["variants"].items()} for id,r in cohort.items()}
        macro={}
        for m in MODES:
            macro[m]={}
            for s in ("small","large"):
                rs=[r[m][s] for r in by.values()]
                macro[m][s]={k: (int(sum(z[k] for z in rs)) if k.startswith("n_") else float(np.mean([z[k] for z in rs if z[k] is not None])) if any(z[k] is not None for z in rs) else None) for k in rs[0]}
        return {"per_scene":by,"macro":macro}
    tr=report(training);va=report(dev)
    result={"evidence":"development-only feature gallery; prior-seen validation, no official test access",
            "calibration_ids":TRAIN,"validation_ids":VALID,"hashes":hashes,"thresholds":thresholds,
            "threshold_policy":"train large gallery; strict > max of group-wise empirical 95th percentiles",
            "train":tr,"validation":va,"train_resources":train_resources,"validation_resources":dev_resources,
            "elapsed_s":time.perf_counter()-start}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False)
    for m,r in va["macro"].items():
        print(m,{s:{k:round(z[k],4) for k in ("rank1","accepted_correct","accepted_wrong","false_accept_near_absent","false_accept_far_absent","false_accept_other_absent")} for s,z in r.items()},flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for flag in ("data","prior","dev-prior","field","weights","dinov3-repo","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
