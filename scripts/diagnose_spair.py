"""Mechanism diagnostics on the locked SPair development subset.
Not an independent test, not a proposed method. No features retained.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image

from visual_debias.projection import fit_blank_basis, remove_subspace, unit_rows
from visual_debias.spair import validation_ids, pair_annotation, grid_centers, nearest_grid_ids

def run(args):
    output=Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    baseline=json.loads(Path(args.baseline).read_text())
    assert baseline["evidence"]=="spair_val" and baseline["size"]==768 and baseline["rank"]==20
    ids=validation_ids(args.spair, per_category=12, seed=20261224)
    assert ids==baseline["pair_ids"] and len(ids)==216
    weight=Path(args.weights)
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==baseline["weight_sha256"]
    sys.path.insert(0,str(Path(args.dinov3_repo).resolve()))
    from dinov3.hub.backbones import dinov3_vits16
    torch.manual_seed(20261224)
    torch.backends.cuda.matmul.allow_tf32=False
    model=dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(str(weight),map_location="cpu",weights_only=True),strict=True)
    model=model.eval().cuda()
    size=768; grid=48; width=384
    mean=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    def encode(rgb):
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].to("cuda",dtype=torch.float32)/255.
        with torch.inference_mode():
            f=model.get_intermediate_layers((x-mean)/std,n=1,reshape=True)[0]
        f=f[0].permute(1,2,0).float().cpu().numpy()
        assert f.shape==(grid,grid,width) and np.isfinite(f).all()
        return f
    basis=fit_blank_basis(encode(np.zeros((size,size,3),dtype=np.uint8)),20)
    def arms(rgb):
        feat=encode(rgb)
        return tuple(remove_subspace(feat,basis,a)[0].astype(np.float32) for a in (0.,1.))
    def read_rgb(path):
        with Image.open(path) as im:
            im=im.convert("RGB")
            return im.size,np.asarray(im.resize((size,size),Image.Resampling.BICUBIC)).copy()
    @lru_cache(maxsize=64)
    def cached(path):
        original,rgb=read_rgb(path)
        a,b=arms(rgb)
        return original,a.reshape(-1,width),b.reshape(-1,width)
    transitions=Counter()
    rank_hist={a:Counter() for a in ("raw","fixed")}
    disp=defaultdict(Counter)
    pair_rates=defaultdict(list)
    cycle=Counter(); cycle_pairs=defaultdict(list); union=Counter(); matched=Counter(); m_hist=Counter(); comparisons=defaultdict(Counter); matched_pair_rates=defaultdict(list); blend_pair_rates=[]
    chosen={}
    def get_order(q,t):
        score=unit_rows(q)@unit_rows(t).T
        order=np.argsort(-score,axis=1,kind="stable")
        return score,order
    def bucket(rank):
        if rank==1:return "1"
        if rank<=5:return "2-5"
        if rank<=20:return "6-20"
        return ">20"
    for pair in ids:
        cat,paths,q,t,scale=pair_annotation(args.spair,pair)
        chosen.setdefault(cat,(str(paths[0].resolve()),q))
        ss,ra,fa=cached(str(paths[0].resolve()))
        ts,rb,fb=cached(str(paths[1].resolve()))
        sc=grid_centers(ss,(grid,grid)); tc=grid_centers(ts,(grid,grid))
        qi=nearest_grid_ids(q,sc)
        valid=np.linalg.norm(tc[None,:,:]-t[:,None,:],axis=-1)<=.1*scale
        assert valid.any(1).all()
        ranks=[]; orders=[]; score_maps=[]
        for tag,a,b in (("raw",ra,rb),("fixed",fa,fb)):
            score,order=get_order(a[qi],b)
            orders.append(order); score_maps.append(score)
            good=np.take_along_axis(valid,order,axis=1)
            rank=1+np.argmax(good,axis=1)
            ranks.append(rank)
            rank_hist[tag].update(bucket(int(x)) for x in rank)
            pair_rates[tag].append([float((rank==1).mean()),float((rank<=5).mean())])
        raw,fixed=ranks
        # Exact same per-query budget as the deduplicated two-arm shortlist.
        m=np.asarray([len(set(oa[:5]).union(ob[:5])) for oa,ob in zip(*orders)])
        m_hist.update(int(x) for x in m)
        hit_union=np.minimum(raw,fixed)<=5
        hit_raw=raw<=m
        hit_fixed=fixed<=m
        for tag,hit in (("union",hit_union),("raw_m",hit_raw),("fixed_m",hit_fixed)):
            matched[tag]+=int(hit.sum())
            matched_pair_rates[tag].append(float(hit.mean()))
        for tag,hit in (("raw_m",hit_raw),("fixed_m",hit_fixed)):
            comparisons[tag]["union_only"]+=int((hit_union & ~hit).sum())
            comparisons[tag]["single_only"]+=int((~hit_union & hit).sum())
            comparisons[tag]["both"]+=int((hit_union & hit).sum())
        # Identical L2-normalized cosine score maps, fixed 50:50 blend.
        blend_order=np.argsort(-(.5*score_maps[0]+.5*score_maps[1]),axis=1,kind="stable")
        blend_rank=1+np.argmax(np.take_along_axis(valid,blend_order,axis=1),axis=1)
        matched["blend_top1"]+=int((blend_rank==1).sum())
        matched["blend_top5"]+=int((blend_rank<=5).sum())
        matched["blend_top10"]+=int((blend_rank<=10).sum())
        blend_pair_rates.append([float((blend_rank==1).mean()),float((blend_rank<=5).mean())])
        inverse=[np.argsort(o,axis=1,kind='stable')+1 for o in orders]
        # Fixed reverse-rank consistency, no labels used for selection. Use
        # every source patch as a reverse candidate (not keypoint labels).
        lists=[np.union1d(oa[:5],ob[:5]) for oa,ob in zip(*orders)]
        all_targets=np.unique(np.concatenate([np.concatenate(lists),np.concatenate([oa[:mm] for oa,mm in zip(orders[0],m)]),np.concatenate([ob[:mm] for ob,mm in zip(orders[1],m)])]))
        backward=[unit_rows(bb[all_targets])@unit_rows(aa).T for aa,bb in ((ra,rb),(fa,fb))]
        target_lookup={int(x):i for i,x in enumerate(all_targets)}
        for tag in ("union","raw_m","fixed_m"):
            chosen_hits=[]
            for j,mm in enumerate(m):
                candidates=lists[j] if tag=="union" else orders[0 if tag=="raw_m" else 1][j,:mm]
                ii=np.array([target_lookup[int(c)] for c in candidates])
                qidx=qi[j]
                rr=[]
                for back in backward:
                    scores=back[ii]
                    actual=scores[:,qidx,None]
                    # rank including stable source-index tie order
                    rr.append(1+((scores>actual)|((scores==actual)&(np.arange(scores.shape[1])[None,:]<qidx))).sum(1))
                reverse=np.minimum(rr[0],rr[1])
                scores_forward=1./(60+inverse[0][j,candidates])+1./(60+inverse[1][j,candidates])
                ordered=np.lexsort((candidates,-scores_forward,reverse))
                pred=candidates[ordered[0]]
                chosen_hits.append(bool(valid[j,pred]))
            cycle[tag]+=sum(chosen_hits)
            cycle_pairs[tag].append(float(np.mean(chosen_hits)))
        # Fixed reciprocal rank fusion, a standard no-training comparator, not a novel method.
        fused=np.argsort(-(1./(60+inverse[0])+1./(60+inverse[1])),axis=1,kind='stable')
        fused_rank=1+np.argmax(np.take_along_axis(valid,fused,axis=1),axis=1)
        pair_rates['rrf60'].append([float((fused_rank==1).mean()),float((fused_rank<=5).mean())])
        union['rrf60_top1']+=int((fused_rank==1).sum());union['rrf60_top5']+=int((fused_rank<=5).sum());union['rrf60_top10']+=int((fused_rank<=10).sum())
        union['raw_top10']+=int((raw<=10).sum());union['fixed_top10']+=int((fixed<=10).sum())
        union['union_candidate_count']+=sum(len(set(oa[:5]).union(ob[:5])) for oa,ob in zip(*orders))
        src_as_tgt=(q+.5)*np.asarray(ts)/np.asarray(ss)-.5
        displacement=np.linalg.norm(src_as_tgt-t,axis=1)/scale
        for a,b,dist in zip(raw,fixed,displacement):
            key=("right" if a==1 else "wrong")+"-"+("right" if b==1 else "wrong")
            transitions[key]+=1
            label="<0.1" if dist<.1 else ("0.1-0.3" if dist<.3 else ">=0.3")
            disp[label]["n"]+=1; disp[label]["raw_top1"]+=int(a==1); disp[label]["fixed_top1"]+=int(b==1)
            union["raw_top5"]+=int(a<=5);union["fixed_top5"]+=int(b<=5)
            union["either_top5"]+=int(min(a,b)<=5);union["either_top1"]+=int(min(a,b)==1)
            union["fixed_miss_raw_top5"]+=int(b>1 and a<=5)
            union["fixed_miss_but_either_top5"]+=int(b>1 and min(a,b)<=5)
    for tag,base_tag in (("raw","raw"),("fixed","blank_svd")):
        avg=np.mean(pair_rates[tag],axis=0)
        assert np.allclose(avg,[baseline["summary"][base_tag]["top1"],baseline["summary"][base_tag]["topk"]],atol=1e-9)
    # Known content translation: selected natural validation images, no wrap,
    # displace exactly four patches left/right; query source annotated landmarks.
    # The full image's global context changes; not a pure position intervention.
    # Search only common visible target region (exclude newly blank border).
    shift_scores=defaultdict(Counter)
    shift_image_means=defaultdict(list)
    for cat,(path,q) in sorted(chosen.items()):
        ss,rgb=read_rgb(path); orig=arms(rgb)
        centers=grid_centers(ss,(grid,grid)); ids0=nearest_grid_ids(q,centers)
        for dx in (-4,4):
            n=abs(dx)*16
            shifted=np.zeros_like(rgb)
            if dx>0: shifted[:,n:]=rgb[:,:-n]
            else: shifted[:,:-n]=rgb[:,n:]
            other=arms(shifted)
            keep=(ids0%grid+dx>=0)&(ids0%grid+dx<grid)
            # Also ensure same-coordinate distractor is on real image content.
            keep &= (ids0%grid>=max(dx,0))&(ids0%grid<grid+min(dx,0))
            qi=ids0[keep]
            if len(qi)==0: continue
            tgt=qi+dx
            cand=np.arange(grid*grid)
            cand=cand[(cand%grid>=max(dx,0))&(cand%grid<grid+min(dx,0))]
            # verify literal RGB patch content equality for every aligned match
            for a,b in zip(qi,tgt):
                y,x=divmod(int(a),grid); yy,xx=divmod(int(b),grid)
                assert np.array_equal(rgb[y*16:(y+1)*16,x*16:(x+1)*16],
                                      shifted[yy*16:(yy+1)*16,xx*16:(xx+1)*16])
            for label,a,b in zip(("raw","fixed"),orig,other):
                a=a.reshape(-1,width); b=b.reshape(-1,width)
                _,order=get_order(a[qi],b[cand]); pred=cand[order]
                success=(pred[:,0]==tgt)
                top5=(pred[:,:5]==tgt[:,None]).any(1)
                scores=shift_scores[label]
                scores["n"]+=len(qi);scores["exact_top1"]+=int(success.sum())
                scores["exact_top5"]+=int(top5.sum());scores["same_coordinate_top1"]+=int((pred[:,0]==qi).sum())
                scores["true_similarity_sum"]+=float((a[qi]*b[tgt]).sum(1).sum())
                scores["same_similarity_sum"]+=float((a[qi]*b[qi]).sum(1).sum())
                shift_image_means[label].append(float(success.mean()))
    result={"evidence":"locked_validation_mechanism_diagnostic",
            "baseline_count":len(ids),"query_count":sum(transitions.values()),
            "query_transitions":dict(transitions),"first_correct_rank_histogram":dict(rank_hist),
            "candidate_union":dict(union),"cycle_top1":dict(cycle),"cycle_pair_mean_top1":{k:float(np.mean(v)) for k,v in cycle_pairs.items()},"exact_budget_counts":dict(matched),"union_size_histogram":dict(m_hist),"equal_budget_unique_hits":dict(comparisons),"exact_budget_pair_mean":{k:float(np.mean(v)) for k,v in matched_pair_rates.items()},"blend50_pair_mean":np.mean(blend_pair_rates,axis=0).tolist(),"rrf60_pair_mean":np.mean(pair_rates["rrf60"],axis=0).tolist(),"normalized_displacement_bins":dict(disp),
            "shift_protocol":"18 source photos chosen by first locked pair/category; exact -/+4 whole-patch horizontal shift, black padding; matched pixel patches verified identical; common visible region only; transformed context differs; no learned correction",
            "shift_counts":dict(shift_scores),
            "shift_case_mean_exact_top1":{k:float(np.mean(v)) for k,v in shift_image_means.items()},
            "shift_cases":{k:len(v) for k,v in shift_image_means.items()},
            "baseline_sha256":hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest()}
    with output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","spair","dinov3-repo","weights","output"):
        p.add_argument("--"+flag,required=True)
    run(p.parse_args())
