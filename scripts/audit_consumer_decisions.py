"""R24 local scoring. Strict denominator includes all projections, even failures."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil, isfinite, log
from pathlib import Path

from enterprise_router.protocol import final_action_metrics,gate_results
from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from run_consumer_decisions import INPUTS,SCHEMA,LABELS,WEIGHTS,require,sha,probabilities
from consumer_panel import PLAN,SIZES
from replay_context_studies import write


def latency(times):
    vals = sorted(times)
    require(all(isfinite(x) and x>0 for x in vals),"Invalid duration")
    return dict(n=len(vals),total_s=sum(times),per_second=len(vals)/sum(times),
                **{f"p{q}_ms":1000*vals[ceil(q*len(vals)/100)-1] for q in (50,95,99)})


def decision(row):
    if "error" in row:
        require("choice" not in row and "p" not in row,"Mixed error and action")
        return "missing"
    p = probabilities(dict(zip(LABELS,row["p"],strict=True)))
    require(type(row["truncated"]) is bool and row["choice"]==LABELS[p.index(max(p))],"Decision drift")
    return "missing" if row["truncated"] else row["choice"]


def score(k,rows):
    confusion = {g:Counter() for g in LABELS}
    by_request,by_family = defaultdict(list),defaultdict(list)
    actions,failures,loss,bs = [],[],[],[]
    for m,r in rows:
        g,a = m["gold"],decision(r)
        confusion[g][a]+=1
        actions.append(dict(gold_action=g,final_action=a,unfinished=a=="missing"))
        by_request[m["request"]].append((a==g,r["seconds"]))
        by_family[m["family"]].append((m,a))
        if a!=g:
            failures.append(dict(id=m["id"],gold=g,action=a,raw=r.get("choice"),
                                 truncated=r.get("truncated"),error=r.get("error")))
        if a!="missing":
            loss.append(-log(max(r["p"][LABELS.index(g)],1e-12)))
            bs.append(sum((v-int(label==g))**2 for label,v in zip(LABELS,r["p"],strict=True)))
    n = len(rows)
    metrics = final_action_metrics(actions)
    result = dict(total=n,valid=len(bs),correct=n-len(failures),coverage=len(bs)/n,
                  raw_correct=sum(m["gold"]==r.get("choice") for m,r in rows),
                  truncated=sum(r.get("truncated",False) for _,r in rows),
                  errors=sum("error" in r for _,r in rows),
                  confusion=confusion,metrics=metrics,gates=gate_results(metrics,POLICY_THRESHOLDS),
                  brier=sum(bs)/len(bs) if bs else None,nll=sum(loss)/len(loss) if loss else None,
                  latency=latency([r["seconds"] for _,r in rows]),failures=failures)
    if k in ("long","independent","direct"):
        bins = {}
        for length in (2,4,8):
            sub = [v for v in by_request.values() if len(v)==length]
            if sub:
                hits = sum(all(hit for hit,_ in v) for v in sub)
                bins[str(length)] = dict(correct=hits,total=len(sub),passed=hits/len(sub)>=.8,
                                          serial=latency([sum(t for _,t in v) for v in sub]))
        require(sum(x["total"] for x in bins.values())==len(by_request),"Unexpected task count")
        result["whole"] = dict(correct=sum(v["correct"] for v in bins.values()),total=len(by_request),bins=bins)
    if k=="independent":
        result["roles"] = {title:dict(correct=sum(decision(r)==m["gold"] for m,r in rows if m["is_focus"]==focus),
                                       total=sum(m["is_focus"]==focus for m,r in rows))
                           for title,focus in (("focus",True),("anchor",False))}
    if k=="free":
        pairs = defaultdict(Counter)
        for values in by_family.values():
            (m,a),(other,b) = values
            kind = "switch" if m["gold"]!=other["gold"] else "stable"
            pairs[kind].update(total=1,both=int(a==m["gold"] and b==other["gold"]),
                               changed=int(a!=b and "missing" not in (a,b)))
        result["pairs"] = pairs
    if k in ("C_dev","N_dev"):
        needed = ({"00":"clarify","01":"clarify","10":"retrieve","11":"skip"} if k=="C_dev" else
                  {"first_rule_first":"skip","first_rule_second":"retrieve",
                   "second_rule_first":"retrieve","second_rule_second":"skip"})
        grid = Counter()
        for values in by_family.values():
            cells = {m["variant"]:(m["gold"],a) for m,a in values}
            require(len(cells)==len(values) and all(cells[t][0]==g for t,g in needed.items()),"Grid drift")
            grid.update(total=1,grid=int(all(cells[t][1]==g for t,g in needed.items())),
                        whole=int(all(a==g for g,a in cells.values())))
        result["families"] = grid
    if k=="binding":
        result["families"] = dict(total=len(by_family),whole=sum(all(m["gold"]==a for m,a in v)
                                                                  for v in by_family.values()))
    return result


def audit(directory):
    root = directory.parent
    panel = json.loads((root/"panel.json").read_text())
    meta = json.loads((root/"local-labels.json").read_text())
    record = json.loads((directory/"run.json").read_text())
    require(sha(root/"inputs.json")==INPUTS==record["inputs"] and sha(PLAN)==panel["plan"]
            and sha(root/"local-labels.json")==panel["local_labels"] and record["schema"]==SCHEMA,
            "Input provenance mismatch")
    require(record["weights"]==WEIGHTS[record["model"]] and record["status"]=="ok","Wrong weights or failed run")
    file = directory/"predictions.jsonl"
    require(sha(file)==record["predictions"],"Changed predictions")
    pred = [json.loads(l) for l in file.read_text().splitlines()]
    require(len(pred)==len(meta)==record["completed"]==sum(SIZES.values()),"Missing outputs")
    by_panel = defaultdict(list)
    for i,(m,r) in enumerate(zip(meta,pred,strict=True)):
        require(i==m["index"]==r["index"],"Order drift")
        by_panel[m["panel"]].append((m,r))
    require({k:len(v) for k,v in by_panel.items()}==SIZES,"Support mismatch")
    panels = {k:score(k,v) for k,v in by_panel.items()}
    peak = dict(record["sampled_peak"])
    if record["device"]=="cuda":
        samples = [int(v.split(",")[1]) for v in (directory/"gpu.csv").read_text().splitlines() if v.strip()]
        require(len(samples)>2,"Insufficient GPU samples")
        peak["gpu_used_bytes"] = max(samples)*2**20
        peak["samples"] = len(samples)
        peak["gpu_headroom_gib"] = {str(b):b-max(samples)/1024 for b in (8,12)}
    return dict(audit=sha(__file__),run=sha(directory/"run.json"),model=record["model"],device=record["device"],
                inputs=INPUTS,peak=peak,panels=panels)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    report = audit(args.directory)
    write(args.output,report)
    for k,v in report["panels"].items():
        print(k,v["valid"],v["correct"],v["raw_correct"],round(v["latency"]["p95_ms"],2),
              v.get("whole",{}).get("correct"),v.get("pairs",v.get("families")))
    print(report["peak"])
