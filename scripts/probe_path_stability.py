"""Frozen continuous attenuation path audit using the original three map families."""
import argparse
import numpy as np
from scripts.probe_anchor_shams import main,confidence
from visual_debias.path_stability import path_gaps
from visual_debias.reliability import percentile_rank

ARMS=("blank_full","random20_20261225","random69_20261225")

def extra_scores(r,p,ax,az,idx,grid):
    ret={}
    for key in ARMS:
        q=ax[key][0][idx];z=az[key][0]
        values=path_gaps(r,q@z.T,(z*z).sum(1),(q*q).sum(1),p,grid)
        for mode,d in values.items():
            prefix=key+"_"+mode
            for metric,v in d.items():
                if metric in ("endpoint_gap","sample_gap","envelope_gap"):
                    ret["anchor_path_"+prefix+"_"+metric]=v
                else:
                    ret["path_"+prefix+"_"+metric]=v
    return ret

def evaluate(rows):
    result=confidence(rows)
    raw=np.array([r["raw"] for r in rows],bool)
    def scores(k):return np.array([r["scores"][k] for r in rows])
    audit={}
    def rank(k):return percentile_rank(scores(k))
    strong=(rank("max")+rank("sep")+rank("reverse"))/3
    blank=(3*strong+rank("anchor_blank_full"))/4
    def at_n(conf,n):
        if not n:return None
        order=np.argsort(-conf,kind="stable")[:n]
        return float(1-raw[order].mean())
    for arm in ARMS:
        for mode in ("exact","basin"):
            prefix=arm+"_"+mode
            cert=scores("path_"+prefix+"_certified").astype(bool)
            ep=scores("path_"+prefix+"_endpoint_agreement").astype(bool)
            esc=scores("path_"+prefix+"_sample_escape").astype(bool)
            def rate(mask):
                n=int(mask.sum())
                return {"count":n,"coverage":n/len(raw),"risk":float(1-raw[mask].mean()) if n else None}
            audit[prefix]={"certified":rate(cert),"unresolved":rate(~cert),"endpoint_agree":rate(ep),
                           "sample_escape":rate(esc),"same_endpoint_sample_escape":int((ep&esc).sum()),
                           "endpoint_agree_unresolved":int((ep&~cert).sum())}
            n=int(cert.sum())
            matched={"strong":strong,"sep":scores("sep"),"blank_combo":blank,
                     "endpoint_gap":scores("anchor_path_"+prefix+"_endpoint_gap"),
                     "sample_gap":scores("anchor_path_"+prefix+"_sample_gap")}
            for other in ARMS:
                matched[other+"_envelope"]=scores("anchor_path_"+other+"_"+mode+"_envelope_gap")
            audit[prefix]["matched_count_risk"]={k:at_n(v,n) for k,v in matched.items()}
            assert audit[prefix]["matched_count_risk"][arm+"_envelope"]==audit[prefix]["certified"]["risk"]
    result["audit"]=audit
    # Only retain relevant risk lines and prior reference, not all nonpath shams.
    keep=[k for k in result["pooled"] if k in ("strong","sep","blank_full_combo","blank_full_robust",
          "random20_20261225_combo","random69_20261225_combo") or k.startswith("path_")]
    for key in ("pooled","within"):result[key]={k:result[key][k] for k in keep}
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline","energy","spair","dinov3-repo","weights","bark","graf","spair-prior","oxford-prior","output"):p.add_argument("--"+flag,required=True)
    main(p.parse_args(),extra_score_hook=extra_scores,evaluator=evaluate,evidence="continuous_path_audit_development_only")
