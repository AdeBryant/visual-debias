"""Re-analyze saved development signals; no new GPU, predictions or holdout."""
import argparse,json,hashlib
from pathlib import Path
from scripts.probe_reliability import evaluate
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--output",required=True);args=p.parse_args()
    source=Path(args.input);a=json.loads(source.read_text());rows=a["local_query_records"]
    result={"all":evaluate(rows),"folds":{k:evaluate([r for r in rows if r["category"] in v]) for k,v in a["fold_categories"].items()},
            "prior_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
    for k,r in (("all",result["all"]),*result["folds"].items()):
        previous=a["all"] if k=="all" else a["folds"][k]
        for field in ("risk","route"):assert all(r[field][tag]==value for tag,value in previous[field].items())
    with Path(args.output).open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
if __name__=="__main__":main()
