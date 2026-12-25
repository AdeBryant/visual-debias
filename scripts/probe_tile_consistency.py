"""Real 1500px aerial tiled feature consistency and frozen-budget building probe.
Train calibration and classifier on exactly three named official train scenes;
evaluate four official validation scenes, never test.
"""
import argparse,hashlib,json,sys,time
from itertools import combinations,product
from pathlib import Path
import numpy as np
from PIL import Image
import torch,cv2
from sklearn.linear_model import LogisticRegression
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import field_rms,match_field_rms,correct_field
from visual_debias.tile_consistency import overlap_indices,stitch,fit_weighted_tile_field

TRAIN=("22678915_15","23278885_15","23878915_15")
VALID=("22978945_15","23429155_15","23579050_15","23728930_15")
TEST=("22828930_15","22828990_15","22829050_15","23429020_15","23429080_15","23578960_15","23579005_15","23729035_15","23879080_15","24179065_15")
G=93;T=48;P=16;SIZE=G*P;C=768;SEED=20261225
LAYOUTS={"A":tuple(product((0,24,45),repeat=2)),"B":tuple(product((0,23,45),repeat=2)),"C":tuple(product((0,20,45),repeat=2)),"D":tuple(product((0,45),repeat=2))}
CAL=tuple(sorted(set(LAYOUTS["A"])|set(LAYOUTS["B"])))
ALL=tuple(sorted(set(CAL)|set(LAYOUTS["C"])))

def main(args):
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    start=time.perf_counter();cv2.setNumThreads(1)
    w=Path(args.weights);assert hashlib.sha256(w.read_bytes()).hexdigest()=="73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vitb16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vitb16(pretrained=False)
    model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None];std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        assert rgb.shape==(T*P,T*P,3)
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C)).astype(np.float32)
    blank=fit_blank_basis(encode(np.zeros((T*P,T*P,3),np.uint8)),20).vectors
    hashes={}
    def read(split,id):
        root=Path(args.data);sat=root/f"{split}_sat_{id}.tiff";mp=root/f"{split}_map_{id}.tif"
        for p in (sat,mp):hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(sat) as im:
            assert im.size==(1500,1500) and im.mode=="RGB"
            rgb=np.asarray(im)[:SIZE,:SIZE].copy()
        with Image.open(mp) as im:
            assert im.size==(1500,1500) and im.mode=="RGB"
            a=np.asarray(im)[:SIZE,:SIZE].copy()
        assert np.all((a[:,:,0]==0)|(a[:,:,0]==255)) and not a[:,:,1:].any()
        labels=a[:,:,0]>0
        # Handle broad pure-white missing image tiles without label-dependent selection.
        white=(rgb==255).all(2).reshape(G,P,G,P).mean((1,3))
        valid=white<.99
        coarse=labels.reshape(G,P,G,P).mean((1,3))>=.5
        return rgb,labels,coarse.ravel(),valid.ravel()
    def encode_tiles(rgb,origins):
        return {(y,x):encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P]) for y,x in origins}
    train={};scarce={};scarce_stats={}
    accum={};native=np.zeros((T*T,C));native_count=np.zeros(T*T)
    cohort={}
    def solve(acc):
        a,b,d,weights=[],[],[],[]
        for aa,bb,s,n in acc.values():
            v=n>0;a.append(aa[v]);b.append(bb[v]);d.append(s[v]/n[v,None]);weights.append(n[v])
        return fit_weighted_tile_field(T*T,np.concatenate(a),np.concatenate(b),np.concatenate(d),np.concatenate(weights))
    for si,id in enumerate(TRAIN):
        rgb,labels,coarse,valid=read("train",id)
        local_acc={};local_mean=np.zeros_like(native);local_count=np.zeros_like(native_count)
        tiles=encode_tiles(rgb,CAL)
        train[id]=(tiles,coarse,valid)
        local_mask=valid.reshape(G,G)
        for (y,x),f in tiles.items():
            v=local_mask[y:y+T,x:x+T].ravel()
            native[v]+=f[v];native_count[v]+=1;local_mean[v]+=f[v];local_count[v]+=1
        for oa,ob in combinations(CAL,2):
            a,b,p=overlap_indices(oa,ob,(T,T),(G,G))
            if not len(a):continue
            dy=ob[0]-oa[0];dx=ob[1]-oa[1];key=(dy,dx)
            v=valid[p]
            if key not in accum:accum[key]=[a,b,np.zeros((len(a),C)),np.zeros(len(a))]
            aa,bb,s,n=accum[key];assert np.array_equal(a,aa) and np.array_equal(b,bb)
            s[v]+=tiles[ob][b[v]].astype(float)-tiles[oa][a[v]]
            n[v]+=1
            if key not in local_acc:local_acc[key]=[a,b,np.zeros((len(a),C)),np.zeros(len(a))]
            _,_,ls,ln=local_acc[key];ls[v]+=tiles[ob][b[v]].astype(float)-tiles[oa][a[v]];ln[v]+=1
        one,st=solve(local_acc);del local_acc
        observed=local_count>0
        mean_one=np.zeros_like(local_mean);mean_one[observed]=local_mean[observed]/local_count[observed,None]
        mean_one[observed]-=mean_one[observed].mean(0)
        scarce["graph_s"+str(si)]=one;scarce["bfd_s"+str(si)]=match_field_rms(mean_one,one)
        scarce_stats[id]={**st,"graph_rms":field_rms(one),"bfd_original_rms":field_rms(mean_one),"unobserved_bfd_positions":int((~observed).sum())}
        cohort[id]={"valid_patches":int(valid.sum()),"building_patches":int((coarse&valid).sum())}
    a,b,d,weights=[],[],[],[]
    for aa,bb,s,n in accum.values():
        v=n>0;a.append(aa[v]);b.append(bb[v]);d.append(s[v]/n[v,None]);weights.append(n[v])
    field,fit=fit_weighted_tile_field(T*T,np.concatenate(a),np.concatenate(b),np.concatenate(d),np.concatenate(weights))
    assert np.all(native_count>0)
    pos=native/native_count[:,None];pos-=pos.mean(0)
    matched=match_field_rms(pos,field);shuffle=field[np.random.default_rng(SEED).permutation(T*T)]
    fields={"bfd":pos,"matched_bfd":matched,"graph":field,"shuffle":shuffle,**scarce}
    modes=("raw_uniform","raw_taper","blank_uniform","blank_taper","bfd_uniform","matched_bfd_uniform","graph_uniform","graph_taper","shuffle_uniform",*(k+"_uniform" for k in scarce))
    def corrected(tiles,mode):
        kind=mode.rsplit("_",1)[0]
        if kind=="raw":return tiles
        if kind=="blank":return {k:unit_rows(v-(v@blank)@blank.T).astype(np.float32) for k,v in tiles.items()}
        return {k:correct_field(v,fields[kind]).astype(np.float32) for k,v in tiles.items()}
    def mosaic(tiles,layout,mode):
        return stitch({k:tiles[k] for k in LAYOUTS[layout]},(G,G),(T,T),mode.endswith("taper"))
    # Train equal-budget per-feature heads on layout A only. Same fixed sampled
    # patch indices for every method; separate fixed raw head transfer check.
    chosen={}
    for id,(tiles,y,valid) in train.items():
        rng=np.random.default_rng(SEED);idx=[]
        for cls in (False,True):
            v=np.flatnonzero(valid&(y==cls));n=min(1024,len(v))
            if n<1:raise ValueError("No class in training tile")
            idx.extend(rng.choice(v,n,replace=False).tolist())
        chosen[id]=np.array(idx)
    heads={}
    for mode in modes:
        X=[];Y=[]
        for id,(tiles,y,valid) in train.items():
            m=mosaic(corrected(tiles,mode),"A",mode);idx=chosen[id];X.append(m[idx]);Y.append(y[idx])
        X=np.concatenate(X);Y=np.concatenate(Y)
        heads[mode]=LogisticRegression(C=1.,solver="lbfgs",max_iter=150,class_weight="balanced",random_state=SEED).fit(X,Y)
    del train
    def binary_metrics(pred,truth,mask):
        p=pred[mask];t=truth[mask];tp=int((p&t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum())
        return {"n":len(p),"iou":tp/max(1,tp+fp+fn),"f1":2*tp/max(1,2*tp+fp+fn)}
    def overlap_drift(tiles,layout,valid):
        total=0.;n=0
        for oa,ob in combinations(LAYOUTS[layout],2):
            a,b,p=overlap_indices(oa,ob,(T,T),(G,G));v=valid[p]
            if not v.any():continue
            gap=1-np.sum(tiles[oa][a[v]]*tiles[ob][b[v]],axis=1)
            total+=float(gap.sum());n+=len(gap)
        return total/n
    def overlap_retrieval(tiles,layout,valid):
        hit=near=n=0;target_xy=np.stack(np.divmod(np.arange(T*T),T),axis=1)
        for oa,ob in combinations(LAYOUTS[layout],2):
            a,b,p=overlap_indices(oa,ob,(T,T),(G,G));ok=np.flatnonzero(valid[p])
            if not len(ok):continue
            q=ok[np.linspace(0,len(ok)-1,min(32,len(ok)),dtype=int)]
            for aa,bb,src,dst in ((a,b,oa,ob),(b,a,ob,oa)):
                pred=(tiles[src][aa[q]]@tiles[dst].T).argmax(1)
                hit+=int((pred==bb[q]).sum());near+=int((np.linalg.norm(target_xy[pred]-target_xy[bb[q]],axis=1)<=1.).sum());n+=len(q)
        return {"n":n,"exact":hit/max(1,n),"near1":near/max(1,n)}
    def mismatch(a,b,valid):
        A=a.reshape(G,G,C);B=b.reshape(G,G,C);v=valid.reshape(G,G)
        ok=v[:,:-4]&v[:,4:]
        return float((1-(A[:,:-4][ok]*B[:,4:][ok]).sum(1)).mean())
    def logits(head,x):
        return head.decision_function(x).reshape(G,G).astype(np.float32)
    def upscale(x):return cv2.resize(x,(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)>0
    boundary=np.zeros((G,G),bool)
    for p in (24,45,48,72):
        boundary[max(0,p-1):min(G,p+1),:]=True;boundary[:,max(0,p-1):min(G,p+1)]=True
    pix_boundary=np.repeat(np.repeat(boundary,P,0),P,1)
    bd=np.zeros((G,G),bool)
    for p in (45,48):bd[p-1:p+1,:]=True;bd[:,p-1:p+1]=True
    pix_D_boundary=np.repeat(np.repeat(bd,P,0),P,1)
    cases={}
    eval_ids=VALID if args.split=='valid' else TEST
    for id in eval_ids:
        rgb,labels,y,valid=read(args.split,id)
        pix_valid=np.repeat(np.repeat(valid.reshape(G,G),P,0),P,1)
        tiles=encode_tiles(rgb,ALL);case={}
        for mode in modes:
            c=corrected(tiles,mode);A=mosaic(c,"A",mode);B=mosaic(c,"B",mode);Z=mosaic(c,"C",mode);D=mosaic(c,"D",mode)
            head=heads[mode];pA=upscale(logits(head,A));pB=upscale(logits(head,B));pC=upscale(logits(head,Z));pD=upscale(logits(head,D))
            case[mode]={"overlap_A":overlap_drift(c,"A",valid),"overlap_C":overlap_drift(c,"C",valid),"overlap_D":overlap_drift(c,"D",valid),
                        "retrieve_D":overlap_retrieval(c,"D",valid),
                        "layout_AB":float((1-(A[valid]*B[valid]).sum(1)).mean()),"layout_AC":float((1-(A[valid]*Z[valid]).sum(1)).mean()),
                        "wrong_AC":mismatch(A,Z,valid),"layout_AD":float((1-(A[valid]*D[valid]).sum(1)).mean()),"prediction_disagree_AD":float((pA[pix_valid]!=pD[pix_valid]).mean()),"prediction_disagree_AC":float((pA[pix_valid]!=pC[pix_valid]).mean()),
                        "A":binary_metrics(pA,labels,pix_valid),"B":binary_metrics(pB,labels,pix_valid),"C":binary_metrics(pC,labels,pix_valid),
                        "seam_A":binary_metrics(pA,labels,pix_valid&pix_boundary),"D":binary_metrics(pD,labels,pix_valid),"seam_D":binary_metrics(pD,labels,pix_valid&pix_D_boundary),
                        "shared_raw_head_A":binary_metrics(upscale(logits(heads["raw_uniform"],A)),labels,pix_valid)}
        cases[id]=case
        print(id,[(k,round(v["overlap_A"],4),round(v["layout_AC"],4),round(v["A"]["iou"],4),round(v["C"]["iou"],4)) for k,v in case.items()])
    summary={}
    for mode in modes:
        vs=[r[mode] for r in cases.values()]
        summary[mode]={k:float(np.mean([v[k] for v in vs])) for k in ("overlap_A","overlap_C","overlap_D","layout_AB","layout_AC","layout_AD","wrong_AC","prediction_disagree_AC","prediction_disagree_AD")}
        summary[mode]["retrieve_D"]={k:float(np.mean([v["retrieve_D"][k] for v in vs])) for k in ("n","exact","near1")}
        for k in ("A","B","C","D","seam_A","seam_D","shared_raw_head_A"):
            summary[mode][k]={m:float(np.mean([v[k][m] for v in vs])) for m in ("iou","f1")}
    result={"evidence":"massachusetts_buildings_low_overlap_and_scarce_calibration_probe","train":TRAIN,"evaluation_split":args.split,"evaluation_ids":eval_ids,
            "hashes":hashes,"cohort":cohort,"layouts":LAYOUTS,"calibration_tiles":len(CAL),"validation_tiles_all_layouts":len(ALL),
            "fit":fit,"scarce_stats":scarce_stats,"field_rms":{k:field_rms(v) for k,v in fields.items()},"train_sample_n":sum(len(idx) for idx in chosen.values()),
            "cases":cases,"summary":summary,"elapsed_s":time.perf_counter()-start}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print("fit",fit,"rms",result["field_rms"],"train",cohort)
    for mode,r in summary.items():print(mode,r)
    print("seconds",result["elapsed_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("data","weights","dinov3-repo","output"):p.add_argument("--"+flag,required=True)
    p.add_argument('--split',choices=['valid','test'],default='valid')
    main(p.parse_args())
