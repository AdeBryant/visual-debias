from pathlib import Path
import sys,json,time,hashlib,os,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent
UP=ROOT/"AnomalyDINO-dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0"
DINO=ROOT/"dinov2-7764ea0f912e53c92e82eb78a2a1631e92725fc8"
sys.path.insert(0,str(ROOT/"deps"));sys.path.insert(0,str(UP))
import torch,faiss
from src.backbones import DINOv2Wrapper
from src import detection
from src.utils import list_images
from sklearn.metrics import roc_auc_score,average_precision_score
torch.set_num_threads(4);faiss.omp_set_num_threads(4)
class LocalDINO(DINOv2Wrapper):
    def load_model(self):
        m=torch.hub.load(str(DINO),self.model_name,source="local",pretrained=False)
        state=torch.load(ROOT/"dinov2_vits14_pretrain.pth",map_location="cpu",weights_only=True)
        m.load_state_dict(state,strict=True);m.eval()
        self.patch_size=m.patch_size;self.transform=self._dino_transform()
        return m.to(self.device)
model=LocalDINO("dinov2_vits14","cuda:0",smaller_edge_size=448)
orig=faiss.IndexFlatL2
plan=json.loads((ROOT/"frozen_preparation.json").read_text())
cal=ROOT/"dataset-heldout-calibration"/"pcb1"/"train"/"good";cal.mkdir(parents=True,exist_ok=True)
for f in (ROOT/"dataset-heldout"/"pcb1"/"train"/"good").glob("*"):shutil.copy2(f,cal/f.name)
def capture_run(ds,name):
    d=ROOT/"capture-heldout"/name;d.mkdir(parents=True,exist_ok=True); queries=[];times=[];bank=[]
    class RecordingIndex:
        def __init__(self,dim):self.inner=orig(dim)
        def add(self,x):
            assert x.dtype==np.float32
            bank.append(x.copy());self.inner.add(x)
        def search(self,x,k):
            t=time.perf_counter();dist,nn=self.inner.search(x,k)
            times.append((time.perf_counter()-t)*1000);queries.append((x.copy(),dist.copy(),nn.copy()));return dist,nn
    detection.faiss.IndexFlatL2=RecordingIndex
    np.random.seed(20261228);torch.manual_seed(20261228)
    try:
        scores,t_setup,it=detection.run_anomaly_detection(model,"pcb1",str(ds),n_ref_samples=16,object_anomalies={"pcb1":["bad"] if name=="test" else []},plots_dir=str(d/"native"),save_examples=False,masking=True,mask_ref_images=False,rotation=False,knn_metric="L2_normalized",knn_neighbors=1,faiss_on_cpu=True,seed=0,save_patch_dists=True,save_tiffs=False)
    finally:detection.faiss.IndexFlatL2=orig
    assert len(bank)==1 and len(queries)==len(scores)
    np.save(d/"bank.npy",bank[0],allow_pickle=False)
    rows=[]
    for i,((key,score),(q,dist,nn)) in enumerate(zip(scores.items(),queries)):
        name0=key.split("/",1);map_path=d/"native"/"anomaly_maps"/"seed=0"/"pcb1"/"test"/name0[0]/(Path(name0[1]).stem+".npy")
        assert map_path.is_file()
        # Record actual native distances and query locations for paired replay. For zeros,
        # upstream map alone cannot locate a zero-valued valid query; capture masks separately later.
        np.savez(d/f"query-{i:03d}.npz",q=q,distance=dist,neighbor=nn)
        rows.append({"key":key,"score":float(score),"query_n":len(q),"map_path":str(map_path.relative_to(d)),"faiss_ms":times[i],"upstream_inference_s":float(it[key])})
    out={"set":name,"bank_shape":list(bank[0].shape),"bank_sha256":hashlib.sha256(memoryview(bank[0])).hexdigest(),"native_setup_s":t_setup,"images":rows}
    if name=="test":
        yy=[int(r["key"].startswith("bad/")) for r in rows];ss=[r["score"] for r in rows];out.update(image_auroc=roc_auc_score(yy,ss),image_ap=average_precision_score(yy,ss))
    (d/"native.json").write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!="images"},flush=True)
    return out
a=capture_run(ROOT/"dataset-heldout","test");b=capture_run(ROOT/"dataset-heldout-calibration","cal")
assert a["bank_sha256"]==b["bank_sha256"], "native bank differs across two runs"
print("paired native bank identical",flush=True)


