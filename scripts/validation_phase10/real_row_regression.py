"""Regression only: same stored inputs and real upstream workflows as Phase 8."""
from pathlib import Path
import sys,os,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;P8=ROOT.parent/"phase8-fidelity-v1";OLD=ROOT.parent/"phase7-microsam-v1"
sys.path[:0]=[str(ROOT/"package"),str(OLD),str(P8)]
os.chdir(OLD)
from visual_debias import open_feature_array
import benchmark_microsam as sam
import benchmark_slideflow as slide
torch.set_num_threads(4)
sam.RUN=P8/"heldout-sam";pred=sam.get_predictor()
names=[n for n,*_ in sam.pair_list("test")]
def dense(r):
    out=np.empty(r.shape,np.float32);n=0
    for b in r.iter_rows(chunk_rows=128):
        out[b.coordinates[:,0],b.coordinates[:,1]]=b.values;n+=len(b.values)
    assert n==r.shape[0]*r.shape[1]
    return out
result={"sam_tiles":0,"sam_paired_clicks":0,"wsi":{}}
for name in names:
    src=sam.native_group("test",name);f=src["features"];tiles={};old_tiles={};opened=[]
    try:
        for k in sorted(f.array_keys(),key=int):
            r=open_feature_array(P8/"production-sam"/name/k);opened.append(r)
            a=dense(r);assert np.array_equal(a,r[:]);result["sam_tiles"]+=1
            if name in names[:3]:
                tiles[k]=sam.TileView(r.metadata,lambda a=a:sam.as_bchw(a))
                old_tiles[k]=sam.TileView(r.metadata,lambda r=r:sam.as_bchw(r[:]))
        if name in names[:3]:
            aa=sam.imp(sam.FeatureView(sam.attrd(f),tiles));bb=sam.imp(sam.FeatureView(sam.attrd(f),old_tiles))
            trace=json.loads((sam.RUN/"test"/"traces"/f"{name}.json").read_text())
            for q in trace[:5]:
                def click(em):
                    out,score,_=sam.prompts.segment_from_points(pred,np.array([q["point"]]),np.array([1]),image_embeddings=em,return_all=True)
                    return np.asarray(out[0],bool),int(np.argmax(score))
                m,i=click(aa);n,j=click(bb);assert i==j and np.array_equal(m,n);result["sam_paired_clicks"]+=1
    finally:
        for r in opened:r.close()
    print("sam",name,result["sam_tiles"],flush=True)
slide.RUN=Path("slideflow-pilot-level0");q,_=slide.query_plan();h=slide.head()
for name,path in [("tumor_084",slide.RUN),("test_001",P8/"heldout-slide"),("test_046",P8/"heldout-slide"),("test_065",P8/"heldout-slide"),("test_079",P8/"heldout-slide")]:
    slide.RUN=path;x,v,c,l=slide.get(name)
    with open_feature_array(P8/"production-wsi"/name) as r:
        batches=list(r.iter_rows(chunk_rows=128));coords=np.concatenate([b.coordinates for b in batches]);vals=np.concatenate([b.values for b in batches])
        assert np.array_equal(coords,np.argwhere(v))
        # Read the corresponding original Phase8 interface in bounded horizontal segments.
        for y in np.unique(coords[:,0]):
            i=np.flatnonzero(coords[:,0]==y);xx=coords[i,1];a,b=int(xx.min()),int(xx.max())+1
            assert np.array_equal(vals[i],r.decode_roi(int(y),a,int(y)+1,b)[0,xx-a])
        rec=vals.astype(np.float64);norm=np.maximum(np.linalg.norm(rec,axis=1),1e-30)
        for a in q:
            a=a.astype(np.float64);ss=(rec@a)/(norm*np.linalg.norm(a));order=np.lexsort((np.arange(len(ss)),-ss))[:10]
            assert np.array_equal(r.search(a,k=10,chunk_rows=512).coordinates,coords[order])
        keep=l[v]>=0
        out={"rows":len(vals),"exact_reconstructed_rankings":len(q)}
        if len(np.unique(l[v][keep]))==2:
            rm,_=slide.metric(h,x[v][keep],l[v][keep]);qm,_=slide.metric(h,vals[keep],l[v][keep]);out["fixed_head"]={"native":rm,"row_api":qm}
        result["wsi"][name]=out
    print("slide",name,out,flush=True)
(ROOT/"real-row-regression.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)

