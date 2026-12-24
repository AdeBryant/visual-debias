"""Fixed-RGB origin perturbation and real-photo aligned-difference probes.
Calibration and evaluation are separate subsets of locked development photos.
Uses pinned DINOv3 inference only; applies temporary RoPE output hook, no upstream edits.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from visual_debias.projection import fit_blank_basis, unit_rows
from visual_debias.spair import validation_ids, pair_annotation
from scripts.probe_shift import translate

SIZE=768; GRID=48; STRIDE=16; C=384; RANK=20; SEED=20261225
OFFSETS=(-4,4)

def shifted_rope(module, native, tokens):
    # Compose the native trigonometric output with a constant x-axis phase.
    # Assert pinned separate-axis layout rather than reimplementing forward.
    assert module.normalize_coords=="separate" and not module.training
    sin,cos=native
    assert sin.shape==cos.shape and sin.shape[-2:]==(GRID*GRID,module.D_head)
    phase=(2*math.pi*(2*tokens/GRID))/module.periods
    angle=torch.cat((torch.zeros_like(phase),phase)).repeat(2)
    sp,cp=torch.sin(angle),torch.cos(angle)
    return sin*cp+cos*sp,cos*cp-sin*sp

def basis_from_moment(mat):
    ev,vec=np.linalg.eigh(mat)
    assert ev[-RANK]>0 and np.isfinite(ev).all()
    return vec[:,-RANK:].copy()

def first_block_check(model,x):
    with torch.inference_mode():
        pre,(h,w)=model.prepare_tokens_with_masks(x)
        assert (h,w)==(GRID,GRID)
        blk=model.blocks[0];attn=blk.attn
        qkv=attn.qkv(blk.norm1(pre)).reshape(1,pre.shape[1],3,attn.num_heads,C//attn.num_heads)
        q,k,_=[v.transpose(1,2) for v in torch.unbind(qkv,2)]
        native=model.rope_embed(H=h,W=w);prefix=pre.shape[1]-h*w
        assert prefix==5
        # Compare full patch/patch logits in chunks, not an approximate visual readout.
        q0,k0=attn.apply_rope(q,k,native)
        result={}
        for off in (0,*OFFSETS):
            qt,kt=attn.apply_rope(q,k,shifted_rope(model.rope_embed,native,off))
            stats={}
            for name,qs,qe,ks,ke in (
                ("patch_patch",prefix,pre.shape[1],prefix,pre.shape[1]),
                ("prefix_patch",0,prefix,prefix,pre.shape[1]),
                ("patch_prefix",prefix,pre.shape[1],0,prefix),
                ("prefix_prefix",0,prefix,0,prefix)):
                mx=0.;s2=0.;base_s2=0.;base_max=0.;n=0;changed=0;num_rows=0
                for i in range(qs,qe,128):
                    j=min(qe,i+128)
                    a=q0[:,:,i:j]@k0[:,:,ks:ke].transpose(-1,-2)*attn.scale
                    b=qt[:,:,i:j]@kt[:,:,ks:ke].transpose(-1,-2)*attn.scale
                    d=(a-b).float()
                    mx=max(mx,float(d.abs().max()));s2+=float(d.square().sum());n+=d.numel()
                    base_s2+=float(a.double().square().sum());base_max=max(base_max,float(a.abs().max()))
                    changed+=int((a.argmax(-1)!=b.argmax(-1)).sum());num_rows+=a.shape[0]*a.shape[1]*a.shape[2]
                stats[name]={"max_abs":mx,"rms":math.sqrt(s2/n),"native_rms":math.sqrt(base_s2/n),"native_max":base_max,
                    "relative_rms":math.sqrt(s2/max(base_s2,1e-30)),"slice_argmax_changed":changed/num_rows}
            assert stats["patch_patch"]["relative_rms"]<2e-6, stats
            assert stats["prefix_prefix"]["max_abs"]==0
            if off==0: assert max(v["max_abs"] for v in stats.values())<1e-6, stats
            else: assert min(stats["prefix_patch"]["rms"],stats["patch_prefix"]["rms"])>100*stats["patch_patch"]["rms"], stats
            result[str(off)]=stats
        return result

def main(args):
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    baseline=Path(args.baseline);base=json.loads(baseline.read_text())
    ids=validation_ids(args.spair,per_category=12,seed=20261224)
    assert ids==base["pair_ids"] and base["rank"]==RANK and base["size"]==SIZE
    chosen={}
    for pair in ids:
        cat=pair.rsplit(":",1)[1]
        if cat not in chosen:
            _,paths,*_=pair_annotation(args.spair,pair);chosen[cat]=paths[0]
    photos=sorted(chosen.items())
    assert len(photos)==18 and len({str(p.resolve()) for _,p in photos})==18
    w=Path(args.weights);assert hashlib.sha256(w.read_bytes()).hexdigest()==base["weight_sha256"]
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16
    torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(str(w),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def input_tensor(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        return (x-mean)/std
    def encode(rgb,off=None):
        hook=None
        if off is not None:
            hook=model.rope_embed.register_forward_hook(lambda m,i,o: shifted_rope(m,o,off))
        try:
            with torch.inference_mode():
                f=model.get_intermediate_layers(input_tensor(rgb),n=1,reshape=True)[0]
            return unit_rows(f[0].permute(1,2,0).float().cpu().numpy().reshape(-1,C))
        finally:
            if hook is not None:hook.remove()
    blank=fit_blank_basis(encode(np.zeros((SIZE,SIZE,3),np.uint8)),RANK).vectors
    random,_=np.linalg.qr(np.random.default_rng(SEED).standard_normal((C,RANK)))
    yi,xi=np.mgrid[0:GRID,0:GRID]
    interior=(xi>=5)&(xi<GRID-5)&(yi>=5)&(yi<GRID-5)
    qi=np.flatnonzero(interior.ravel())
    moments={k:np.zeros((C,C)) for k in ("aligned","wrong","origin")}
    evaluative=[];checks={};splits={"calibration":[],"evaluation":[]}
    for idx,(cat,path) in enumerate(photos):
        with Image.open(path) as im:
            rgb=np.asarray(im.convert("RGB").resize((SIZE,SIZE),Image.Resampling.BICUBIC)).copy()
        native=encode(rgb)
        if idx in (0,1):
            checks[cat]=first_block_check(model,input_tensor(rgb))
            zero=encode(rgb,0)
            assert np.max(np.abs(native-zero))<1e-6
            again=encode(rgb)
            assert np.max(np.abs(native-again))<1e-6
        sample=[]
        for off in OFFSETS:
            # Whole-patch RGB shift: common interior content exactly equal at true correspondences.
            shifted=translate(rgb,off*STRIDE)
            j=qi+off
            # Matched-length vertical correspondence error before subtraction.
            bad=j+off*GRID
            assert np.all(j!=bad)
            patches=rgb.reshape(GRID,STRIDE,GRID,STRIDE,3).transpose(0,2,1,3,4).reshape(GRID*GRID,STRIDE,STRIDE,3)
            shifted_patches=shifted.reshape(GRID,STRIDE,GRID,STRIDE,3).transpose(0,2,1,3,4).reshape(GRID*GRID,STRIDE,STRIDE,3)
            assert np.array_equal(patches[qi],shifted_patches[j])
            wrong_identical=float(np.all(patches[qi]==shifted_patches[bad],axis=(1,2,3)).mean())
            t=encode(shifted);o=encode(rgb,off)
            pair={"aligned":(native[qi],t[j]),"wrong":(native[qi],t[bad]),"origin":(native[qi],o[qi])}
            if idx%2==0:
                for tag,(a,b) in pair.items():
                    d=a-b;moments[tag]+=d.T@d
            else:
                sample.append((str(off),pair,wrong_identical))
        splits["calibration" if idx%2==0 else "evaluation"].append(cat)
        if idx%2!=0:evaluative.append((cat,sample))
    bases={"blank":blank,"random":random,**{tag:basis_from_moment(m) for tag,m in moments.items()}}
    table=defaultdict(list)
    for cat,sample in evaluative:
        for off,pairs,wrong_identical in sample:
            for tag,(a,b) in pairs.items():
                d=a-b;energy=float(np.sum(d*d))
                assert energy>1e-9
                for name,u in bases.items():
                    ap,bp=a@u,b@u
                    da,db=unit_rows(a-ap@u.T),unit_rows(b-bp@u.T)
                    table[(tag,name)].append({"capture":float(np.sum((d@u)**2)/energy),
                      "native_energy":float((np.mean(np.sum(ap**2,axis=1))+np.mean(np.sum(bp**2,axis=1)))/2),
                      "raw_drift":energy/len(d),"projected_drift":float(np.mean(np.sum((da-db)**2,axis=1))),
                      "wrong_exact_pixel_fraction":wrong_identical})
    result={"evidence":"mechanism_probe_development_only","baseline_sha256":hashlib.sha256(baseline.read_bytes()).hexdigest(),
       "size":SIZE,"stride":STRIDE,"rank":RANK,"seed":SEED,"token_offsets":OFFSETS,
       "selection":"first source photo per 18 sorted categories; alternate category indices calibration and distinct evaluation; all from locked development only",
       "splits":splits,"n_queries_per_photo_offset":len(qi),"first_block_logits":checks,
       "moments_trace":{k:float(np.trace(m)) for k,m in moments.items()},
       "table":{tag:{name:{f:float(np.mean([v[f] for v in table[(tag,name)]])) for f in table[(tag,name)][0]} for name in bases} for tag in moments}}
    with output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","spair","dinov3-repo","weights","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args())
