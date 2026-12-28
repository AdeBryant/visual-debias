from pathlib import Path
import sys, json, time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/"deps"),str(ROOT/"package"),str(ROOT/"package"/"examples")]
import faiss
from visual_debias import open_feature_array,write_raw_features
from faiss_bank import add_to_faiss_flat
faiss.omp_set_num_threads(4)
def run(split,product,capture):
    p=ROOT/product/"int4"/"bank";d=ROOT/capture
    with open_feature_array(p) as a:
        full=np.ascontiguousarray(a[0,:,:],dtype=np.float32)
    faiss.normalize_L2(full);base=faiss.IndexFlatL2(full.shape[1]);base.add(full)
    info={"bank_rows":len(full),"feature_dim":full.shape[1],"variants":{}}
    for chunk in (128,512,4096):
        idx=faiss.IndexFlatL2(full.shape[1]);t=time.perf_counter()
        with open_feature_array(p) as a:n=add_to_faiss_flat(idx,a,metric="L2_normalized",chunk_rows=chunk)
        setup=(time.perf_counter()-t)*1000
        assert n==len(full)
        np.testing.assert_array_equal(idx.reconstruct_n(0,n),full)
        count=0
        for name in ("test","cal"):
            for qpath in sorted((d/name).glob("query-*.npz")):
                query=np.load(qpath)["q"];d0,k0=base.search(query,1);d1,k1=idx.search(query,1)
                np.testing.assert_array_equal(d0,d1);np.testing.assert_array_equal(k0,k1);count+=1
        info["variants"][str(chunk)]={"queries_exact_to_same_code_monolithic":count,"cold_open_plus_add_ms":setup,"maximum_decoded_batch_payload_bytes":min(chunk,n)*full.shape[1]*4}
    return info
out={"dev":run("dev","persist-dev","capture"),"holdout":run("holdout","persist-heldout","capture-heldout")}
rng=np.random.default_rng(420);v=rng.normal(size=(1,15,73)).astype(np.float32)*5
p=ROOT/"raw-l2-bridge-fixture";write_raw_features(p,v,bits=4)
with open_feature_array(p) as a:
    raw=np.ascontiguousarray(a[0,:,:],dtype=np.float32);idx=faiss.IndexFlatL2(raw.shape[1]);add_to_faiss_flat(idx,a,metric="L2",chunk_rows=4)
    np.testing.assert_array_equal(idx.reconstruct_n(0,len(raw)),raw)
    assert np.max(np.linalg.norm(raw,axis=1))>2
out["raw_l2_fixture"]="preserves raw decoded amplitude exactly"
(ROOT/"bridge-check.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))

