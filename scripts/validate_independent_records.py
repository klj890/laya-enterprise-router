"""R20 fixed first-pass alternatives, using frozen input scores. No encoder call or test-time fitting."""
import argparse
from collections import Counter, defaultdict
from math import inf, nextafter, isfinite
from pathlib import Path

from audit_context_record import check, read, recount
from audit_long_studies import deltas, verify
from audit_record_alignment import binding, verify_support
from audit_record_counterfactual import paired
from replay_context_studies import ROOT, EVIDENCE, digest, write
from sufficiency_panel import rows as structured
from validate_lexical_routing import score_predictions
from validate_short_evidence_binding import panel_hash

PLAN = ROOT/"docs/plans/2026-12-12-independent-records.md"
CF = EVIDENCE/"record-counterfactual-2026-12-12.json"
METHODS = ("rank", "lex", "sem", "mix")


def eligible(log):
    names = log["names"]
    if not names or len(log["target"]) != 1 or any(len(name)!=1 for name in names):
        return False
    return len({x[0] for x in names}) == len(names)


def scores(log):
    if not eligible(log) or log["target"] not in log["names"]:
        return None
    j = log["names"].index(log["target"])
    l,v = log["lexical"][j],log["semantic"][j]
    check(l >= 0 and isfinite(v), "Invalid alignment")
    lex, sem = l/(1+l), (1+v)/2
    return dict(lex=lex,sem=sem,mix=(lex+sem)/2,rank=v==max(log["semantic"]))


def fit(observations):
    check(all(y in ("skip","retrieve") and isfinite(x) for x,y in observations), "Unexpected response")
    pos = [x for x,y in observations if y=="skip"]
    neg = [x for x,y in observations if y=="retrieve"]
    check(pos and neg,"Both training labels are required")
    choices = sorted(set(pos+neg))
    choices.append(nextafter(choices[-1],inf))
    def key(t):
        tp,tn = sum(x >= t for x in pos),sum(x < t for x in neg)
        return len(neg)*tp+len(pos)*tn,tn,t
    _,tn,t = max(map(key,choices))
    return dict(cut=t,positive=len(pos),negative=len(neg),tp=sum(x>=t for x in pos),tn=tn,
                different=len(choices)-1)


def train(meta, logs, folds):
    heads = {}
    for slot in (*range(4),None):
        values = [(r,scores(a)) for r,a,f in zip(meta,logs,folds,strict=True) if f!=slot]
        sample = [(r,x) for r,x in values if x is not None]
        # Named targets absent from the materials have no sentence score to fit.
        scale = 3 if slot is not None else 4
        check(Counter(r["gold"] for r,_ in sample) == {"skip":32*scale,"retrieve":16*scale},
              "Training support")
        check(all(r["id"].startswith("binding-train-") for r,_ in sample), "Training only")
        heads[str(slot)] = dict(ids=panel_hash([r["id"] for r,_ in sample]),
                                domains=sorted({r["domain"] for r,_ in sample}),
                                **{m:fit([(x[m],r["gold"]) for r,x in sample]) for m in METHODS[1:]})
    return heads


def decision(log, baseline, method, head):
    if not eligible(log):
        return baseline
    s = scores(log)
    if s is None:
        return "retrieve"
    enough = s["rank"] if method=="rank" else s[method]>=head[method]["cut"]
    return "skip" if enough else "retrieve"


def feasibility(data, logs, predicted, method):
    groups = defaultdict(dict)
    for r,log,p in zip(data,logs,predicted,strict=True):
        if r["case"]!="both" and r["target"]!="none":
            key = (r["scenario_family_id"],r["case"],r["paraphrase"],r["reverse"])
            groups[key][r["label"]] = (log,p["final_action"]==r["label"])
    check(len(groups)==512, "Pair scope")
    results = defaultdict(Counter)
    for (_,case,_,_),g in groups.items():
        yes,a = g["skip"]
        no,b = g["retrieve"]
        check(all(yes[k]==no[k] for k in ("semantic","names","lexical")) and yes["target"]!=no["target"],
              "The masked inputs differ")
        key = "sem" if method=="rank" else method
        up,down = scores(yes)[key],scores(no)[key]
        results[case].update(n=1,feasible=int(up>down),tied=int(up==down),reversed=int(up<down),actual=int(a and b))
        check(not (a and b) or up>down,"F62 violated")
    return results


def run():
    x,log = verify("record-alignment","")
    check(log["result_sha256"]=="c03944face8f5866a344ef9f156e55948b0e10b49b5e91de556c53a1331393f8" and
          digest(CF)=="adaa3c2d2c8c596c34d1613d39ee64b9f3c6fdaa5c7174b177864d04db305f4e","Unexpected input")
    meta, logs = x["metadata"], x["alignment"]
    verify_support(meta,x["support"])
    folds = x["support"]["folds"]["binding_train"]
    heads = train(meta["binding_train"],logs["binding_train"],folds)
    data = structured()
    check(panel_hash(data)==x["inputs"]["structured"],"Unexpected materials")
    base = x["results"]["B"]
    out = {}
    for method in METHODS:
        panels = {}
        for k,old in base.items():
            slots = folds if k=="binding_train" else [None]*len(meta[k])
            new, rows = [], []
            for p,r,a,i in zip(old["predictions"],meta[k],logs[k],slots,strict=True):
                check(p["id"]==r["id"],"Misaligned observations")
                head = heads[str(i)]
                if i is not None:
                    check(r["domain"] not in head["domains"],"Held domain used")
                new.append(decision(a,p["final_action"],method,head))
                rows.append(dict(id=p["id"],label=p["gold_action"],request_id=p["request_id"],
                                 expected_execution=p["execution"]))
            score = score_predictions(rows,new,group_by_request="whole" in old)
            score.update(correct=sum(r["label"]==y for r,y in zip(rows,new,strict=True)),
                         total=len(new),applicable=sum(eligible(a) for a in logs[k]),
                         present=sum(scores(a) is not None for a in logs[k]))
            score["counts"] = recount(score)
            score["vs_B"] = deltas(old,score)
            score["vs_E"] = deltas(x["results"]["E"][k],score)
            if method!="rank":
                score["vs_rank"] = deltas(out["rank"][k],score)
            if k in ("binding","binding_train"):
                grouped = [dict(r,ok=y==r["gold"],gap=0.) for r,y in zip(meta[k],new,strict=True)]
                score["strata"] = binding(grouped)["strata"]
            if k == "structured":
                score["contrast"] = paired(data,logs[k],score["predictions"],"independent")
                score["feasibility"] = feasibility(data,logs[k],score["predictions"],method)
                by_order = defaultdict(list)
                for r,y in zip(data,new,strict=True):
                    by_order[r["scenario_family_id"],r["target"],r["case"],r["paraphrase"]].append(y)
                check(len(by_order)==960 and all(len(g)==2 for g in by_order.values()),"Order drift")
                score["order_changes"] = sum(a!=b for a,b in by_order.values())
            panels[k] = score
        out[method] = panels
    def assess(arm):
        changes = out[arm]["structured"]["contrast"]["summary"]
        return dict(both=sum(all(p["final_action"]=="skip" for p in g)
                             for g in both_pairs(data,out[arm]["structured"]["predictions"])),
                    binding_retrieve=out[arm]["binding"]["by_execution"]["retrieve"]["correct"],
                    **{k:changes[k]["joint"] for k in ("a_only","near","missing")})
    criteria = {m:assess(m) for m in METHODS}
    passed = [m for m in METHODS[1:] if all((v>=criteria["rank"][k] if k=="binding_retrieve"
                                           else v>criteria["rank"][k]) for k,v in criteria[m].items())]
    return dict(plan=digest(PLAN),code=digest(Path(__file__)),original=log["result_sha256"],
                earlier=digest(CF),heads=heads,criteria=criteria,passed=passed,results=out)


def both_pairs(data,predictions):
    grouped = defaultdict(list)
    for r,p in zip(data,predictions,strict=True):
        if r["case"]=="both" and r["target"]!="none":
            grouped[r["scenario_family_id"],r["reverse"],r["paraphrase"]].append(p)
    check(len(grouped)==128 and all(len(g)==2 for g in grouped.values()),"Both-pair drift")
    return grouped.values()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = run()
    write(args.output,result)
    print(result["criteria"], result["passed"])

