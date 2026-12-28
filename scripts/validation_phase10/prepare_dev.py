from pathlib import Path
import json,csv,hashlib,shutil
ROOT=Path(__file__).resolve().parent
P3=ROOT.parent/"feature-codec-phase3-dev-v1"/"visa-industrial-pilot-v1"
p=json.loads((P3/"plan.json").read_text(encoding="utf-8"))
dev=p["categories"]["candle"]
def h(row):return hashlib.sha256(("visual-debias-phase10-v1|"+row["image"]).encode()).hexdigest()
keys={"reference":list(dev["gallery"][:16]),"calibration":list(dev["calibration"][:16]),"test_normal":list(dev["test_normal"]),"test_anomaly":list(dev["test_anomaly"])}
def copy_dev(row,role):
    if role=="reference":folder=ROOT/"dataset-dev"/"candle"/"train"/"good"
    elif role=="calibration":folder=ROOT/"dataset-dev-calibration"/"candle"/"test"/"good"
    else:folder=ROOT/"dataset-dev"/"candle"/"test"/("good" if row["label"]=="normal" else "bad")
    folder.mkdir(parents=True,exist_ok=True)
    src=P3/"data"/row["image"]; dst=folder/src.name
    assert src.is_file(),src
    shutil.copy2(src,dst)
    if row["mask"]:
        mask=P3/"data"/row["mask"]
        assert mask.is_file(),mask
        target=ROOT/"dataset-dev"/"candle"/"ground_truth"/"bad"/(src.stem+".png")
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(mask,target)
for role,rr in keys.items():
    for row in rr:copy_dev(row,role)
raw=(P3/"official_1cls.csv").read_bytes();rows=list(csv.DictReader(raw.decode("utf-8").splitlines()))
pcb=[r for r in rows if r["object"]=="pcb1"]
train=sorted([r for r in pcb if r["split"]=="train" and r["label"]=="normal"],key=h)
hold={"reference":train[:16],"calibration":train[16:32],"test_normal":sorted([r for r in pcb if r["split"]=="test" and r["label"]=="normal"],key=h)[:32],"test_anomaly":sorted([r for r in pcb if r["split"]=="test" and r["label"]=="anomaly"],key=h)[:32]}
out={"upstream":"dammsi/AnomalyDINO@dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0","backbone":"facebookresearch/dinov2@7764ea0f912e53c92e82eb78a2a1631e92725fc8 dinov2_vits14 official weights","seed":20261228,"smaller_edge":448,"rotation":False,"masking":True,"mask_reference":False,"knn_metric":"L2_normalized","knn_neighbors":1,"dev":"candle; previously used in Phase3, not independent","dev_rows":keys,"holdout":"pcb1; fresh category chosen before inspecting any heldout pixels or feature results; fixed 32 normal and 32 anomaly official test subset; not full benchmark","holdout_rows":hold,"split_sha256":hashlib.sha256(raw).hexdigest(),"gate":"Use unchanged actual upstream run_anomaly_detection and Faiss Flat-L2 scoring; persisted FP32 parity, compare FP16 Zarr/raw group-affine INT8/INT4 and same-code Zarr control. Code profile frozen only on dev. At most 0.01 drop image AUROC/AP each, 0.02 drop patch/pixel AP if evaluated, no more than 1 extra error at native threshold pre-calibrated on separate normal training images where feasible. At least 25% smaller actual bank bytes vs FP16 Zarr incl metadata. Record reopen time, warm search batch, peak process memory separate; no live speed or RAM claim from persistence-only; no fallback retuning after heldout. If no profile passes stop this integration branch and retain negative results. Exact native score contract for L2-normalized requires renormalizing quantized/FP16 reopened rows; same controls. No test data downloaded yet."}
(ROOT/"frozen_preparation.json").write_text(json.dumps(out,indent=2))
print({k:len(v) for k,v in keys.items()},{k:len(v) for k,v in hold.items()})

