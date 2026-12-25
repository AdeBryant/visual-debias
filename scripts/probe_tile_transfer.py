"""Cross-domain frozen aerial-calibrated field on native DIV2K crop pairs.
No target-domain fitting or image resizing; fixed IDs/geometry from protocol.
"""
import argparse,hashlib,json,sys,time
from itertools import combinations
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis,unit_rows
from visual_debias.additive_field import field_rms,match_field_rms,correct_field
from visual_debias.tile_consistency import overlap_indices,fit_weighted_tile_field
from visual_debias.tile_api import FeatureScene,TileCalibrator
from scripts.probe_tile_consistency import TRAIN,G,T,P,SIZE,C,CAL,SEED
from scripts.download_div2k_subset import IDS

def main(args):
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    start=time.perf_counter()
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
    # Exact previously frozen three-scene field calibration. RGB only.
    stats=json.loads(Path(args.aerial_prior).read_text())
    accum={};native=np.zeros((T*T,C));native_count=np.zeros(T*T)
    encoder_id="dinov3:base:73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c:6876159a11b4df116f30f667f8c9888617df0751:RGB-imagenet:patch16:tile768"
    cal_api=TileCalibrator(encoder_id,(T,T))
    for id in TRAIN:
        p=Path(args.aerial)/f"train_sat_{id}.tiff"
        assert hashlib.sha256(p.read_bytes()).hexdigest()==stats["hashes"][p.name]
        with Image.open(p) as im:
            assert im.size==(1500,1500) and im.mode=="RGB"
            rgb=np.asarray(im)[:SIZE,:SIZE].copy()
        white=(rgb==255).all(2).reshape(G,P,G,P).mean((1,3));valid=(white<.99).ravel()
        tiles={(y,x):encode(rgb[y*P:(y+T)*P,x*P:(x+T)*P]) for y,x in CAL}
        cal_api.add(FeatureScene(id,(G,G),(T,T),tiles,valid.reshape(G,G)))
        for (y,x),v in tiles.items():
            ok=valid.reshape(G,G)[y:y+T,x:x+T].ravel();native[ok]+=v[ok];native_count[ok]+=1
        for oa,ob in combinations(CAL,2):
            a,b,p=overlap_indices(oa,ob,(T,T),(G,G))
            if not len(a):continue
            key=(ob[0]-oa[0],ob[1]-oa[1]);v=valid[p]
            if key not in accum:accum[key]=[a,b,np.zeros((len(a),C)),np.zeros(len(a))]
            aa,bb,s,n=accum[key];assert np.array_equal(a,aa) and np.array_equal(b,bb)
            s[v]+=tiles[ob][b[v]].astype(float)-tiles[oa][a[v]];n[v]+=1
    a,b,d,weights=[],[],[],[]
    for aa,bb,s,n in accum.values():
        v=n>0;a.append(aa[v]);b.append(bb[v]);d.append(s[v]/n[v,None]);weights.append(n[v])
    field,fit=fit_weighted_tile_field(T*T,np.concatenate(a),np.concatenate(b),np.concatenate(d),np.concatenate(weights))
    assert np.isclose(field_rms(field),stats["field_rms"]["graph"],atol=1e-10)
    assert np.isclose(fit["relative_residual"],stats["fit"]["relative_residual"],atol=1e-10)
    api_field=cal_api.fit()
    api_max_delta=float(np.max(np.abs(api_field.vectors-field)))
    assert api_max_delta<1e-6
    if args.field_output:api_field.save(args.field_output)
    print("api equivalence max delta",api_max_delta,flush=True)
    assert np.all(native_count>0)
    pos=native/native_count[:,None];pos-=pos.mean(0)
    fields={"bfd":pos,"matched_bfd":match_field_rms(pos,field),"graph":field,"shuffle":field[np.random.default_rng(SEED).permutation(T*T)]}
    if args.calibrate_only:
        with out.open("x",encoding="utf-8") as f:json.dump({"fit":fit,"field_rms":field_rms(field),"api_equivalence_max_delta":api_max_delta,"elapsed_s":time.perf_counter()-start},f,indent=2)
        return
    tags=("raw","blank",*fields)
    def variants(x):
        return {"raw":x,"blank":unit_rows(x-(x@blank)@blank.T).astype(np.float32),
                **{k:correct_field(x,f).astype(np.float32) for k,f in fields.items()}}
    cases={};skipped={};hashes={}
    coords=np.stack(np.divmod(np.arange(T*T),T),1)
    for id in IDS:
        p=Path(args.natural)/(id+".png")
        if not p.is_file():raise FileNotFoundError(p)
        hashes[id]=hashlib.sha256(p.read_bytes()).hexdigest()
        with Image.open(p) as im:
            im=im.convert("RGB");W,H=im.size;image=np.asarray(im).copy()
        specs=[]
        if W>=1488 and H>=768:specs.append(("horizontal",768,1488,(0,45)))
        if H>=1488 and W>=768:specs.append(("vertical",1488,768,(45,0)))
        if not specs:skipped[id]=[W,H];continue
        result={}
        for label,h,w,offset in specs:
            y0=((H-h)//2)//P*P;x0=((W-w)//2)//P*P
            rgb=image[y0:y0+h,x0:x0+w];dy,dx=offset
            x=variants(encode(rgb[:T*P,:T*P]));z=variants(encode(rgb[dy*P:(dy+T)*P,dx*P:(dx+T)*P]))
            a,b,_=overlap_indices((0,0),offset,(T,T),(h//P,w//P))
            qi=np.linspace(0,len(a)-1,min(128,len(a)),dtype=int)
            r={}
            for k in tags:
                hits=near=0
                for src,dst,aa,bb in ((x[k],z[k],a,b),(z[k],x[k],b,a)):
                    pred=(src[aa[qi]]@dst.T).argmax(1)
                    hits+=int((pred==bb[qi]).sum());near+=int((np.linalg.norm(coords[pred]-coords[bb[qi]],axis=1)<=1.).sum())
                yy,xx=np.divmod(b,T);wrong=b+(4 if dy else 4*T)
                ok=(xx+4<T) if dy else (yy+4<T)
                r[k]={"n":2*len(qi),"exact":hits/(2*len(qi)),"near1":near/(2*len(qi)),
                      "overlap_drift":float((1-(x[k][a]*z[k][b]).sum(1)).mean()),
                      "wrong_drift":float((1-(x[k][a[ok]]*z[k][wrong[ok]]).sum(1)).mean())}
            result[label]=r
        cases[id]={"size":[W,H],"orientations":result}
        print(id,W,H,[(k,round(float(np.mean([v[k]["exact"] for v in result.values()])),4)) for k in tags])
    if not cases:raise ValueError("No feasible native crop")
    metrics=("exact","near1","overlap_drift","wrong_drift")
    by_image={id:{k:{m:float(np.mean([v[k][m] for v in r["orientations"].values()])) for m in metrics} for k in tags} for id,r in cases.items()}
    summary={k:{m:float(np.mean([v[k][m] for v in by_image.values()])) for m in metrics} for k in tags}
    result={"evidence":"zero_target_calibration_aerial_to_native_div2k_crop_transfer","calibration_fit":fit,"aerial_field_rms":field_rms(field),"api_equivalence_max_delta":api_max_delta,
            "ids":IDS,"hashes":hashes,"skipped":skipped,"cases":cases,"image_macro":by_image,"summary":summary,
            "elapsed_s":time.perf_counter()-start}
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print("skipped",skipped,"summary",summary,"seconds",result["elapsed_s"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("aerial","aerial-prior","natural","weights","dinov3-repo","output"):p.add_argument("--"+flag,required=True)
    p.add_argument('--field-output',help='Optional local calibrated field archive (exclusive creation)')
    p.add_argument('--calibrate-only',action='store_true',help='Verify calibration implementation without opening natural images')
    main(p.parse_args())
