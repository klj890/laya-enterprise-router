"""R21: separate the action readout from evidence selection using immutable context contrasts."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from audit_context_record import read, check
from enterprise_router.runtime import LABELS
from replay_context_studies import ROOT, EVIDENCE, digest, write
from run_research_record import execute
from validate_context_dispatch import (
    BATCH_SIZE, EVAL, RIDGE_PENALTY, SNAPSHOT, binding_groups, check_overlap, collect,
    constant_lines, encoded, examples, fit_readout, history, load_cached_model, pair_metrics,
    panel_hash, prepare, query, score_predictions, timed,
)

NAME = "context-residual"
PLAN = ROOT / f"docs/plans/2026-12-12-{NAME}.md"
SOURCES = {
    "context-dispatch": "9a56b83d1fbf8352a47af440bb94956877dfdc9c4656481418a7df7b1837df79",
    "evidence-gate": "5097a0692ff338e5fa274640530f31080e25ea368032fa49fb98e34d373d8e91",
}
VIEWS = ("H","Q","J","D","I","HI")


def load():
    refs = []
    for study, lock in SOURCES.items():
        path = EVIDENCE/f"{study}-2026-12-12/results.json"
        check(digest(path)==lock, "Reference drift")
        refs.append(read(path))
    old, gate = refs
    panels, _ = prepare()
    check({k:panel_hash(v) for k,v in panels.items()} == old["rows_sha256"], "Input drift")
    train = examples()
    check(panel_hash(train)==old["context_sha256"] and all(x["split"]=="train" for x in train),
          "Changed action supervision")
    check_overlap(train,[r for k in EVAL for r in panels[k]])
    constants = constant_lines(panels["long_train"])
    check(sorted(constants)==old["ignored_constant_lines"], "Cleaning drift")
    data = {"train":train, **{k:panels[k] for k in EVAL}}
    pairs = {k:[(query(r),history(r,constants)) for r in rows] for k,rows in data.items()}
    for k in EVAL:
        check(panel_hash(pairs[k])==gate["input_sha256"][k], "Gate inputs differ")
    return data,pairs,old,gate


def partitions(train):
    jobs = []
    for col, values in (("fold",range(4)),("source",("pair","triplet"))):
        for value in values:
            fit = [i for i,r in enumerate(train) if r[col]!=value]
            held = [i for i,r in enumerate(train) if r[col]==value]
            check_overlap([train[i] for i in fit],[train[i] for i in held])
            check(set(train[i]["label"] for i in fit)==set(LABELS) and held, "Missing support")
            jobs.append((col,value,fit,held))
    return jobs


def overlap(a,b):
    qs,hs = map(set,zip(*a))
    pairs = set(a)
    return dict(n=len(b), task=sum(q in qs for q,h in b), history=sum(h in hs for q,h in b),
                both=sum(p in pairs for p in b), no_history=sum(not h for _,h in b))


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def residuals(q,h,j,left,right,empty):
    raw = j.astype(np.float64)-left
    interaction = raw-right+empty
    i = unit(interaction)
    return dict(H=h,Q=q,J=j,D=unit(raw),I=i,HI=np.column_stack((h,i))/np.sqrt(2.))


def representations(pairs,encode):
    q = encode([(u,None) for u,v in pairs])
    h = encode([(v,None) for u,v in pairs])
    return residuals(q,h,encode(pairs),encode([(u,"") for u,v in pairs]),
                     encode([("",v) for u,v in pairs]),encode([("","")]))


def train_scores(arm, train, jobs, features):
    x = features["train"][arm]
    outputs = {k:[None]*len(train) for k in ("fold","source")}
    for col, _, fit, held in jobs:
        model = fit_readout(x[fit],[train[i] for i in fit])
        for index, scores in zip(held,model(x[held]).tolist(),strict=True):
            check(outputs[col][index] is None, "Duplicate fold")
            outputs[col][index] = scores
    model = fit_readout(x,train)
    for k in EVAL:
        outputs[k] = model(features[k][arm]).tolist()
    return outputs


def score(k, rows, actions):
    long = k in ("long","independent","direct")
    report = score_predictions(rows,actions,group_by_request=long)
    report.update(correct=sum(r["label"]==a for r,a in zip(rows,actions,strict=True)),total=len(rows))
    if long:
        report["whole"] = {m:sum(b[m] for b in report["request_completion"].values()) for m in ("correct","total")}
    if k=="free":
        report["pairs"] = pair_metrics(rows,actions)["pairs"]
    if k=="binding":
        report["matched_histories"] = binding_groups(rows,actions)
    if k=="independent":
        details = collect(rows,actions)
        report.update(focus=details["focus"],anchors=details["anchors"])
    return report


def evaluate(arm,scores,data,old,gate):
    results = {}
    for k, values in scores.items():
        rows = data[k] if k in EVAL else data["train"]
        x = np.asarray(values)
        check(x.shape == (len(rows),3) and np.isfinite(x).all(), "Invalid readout")
        raw = [LABELS[i] for i in x.argmax(axis=1)]
        if k in EVAL:
            body = gate["results"]["body"][k]["predictions"]
            ref = gate["results"]["both"][k]
            actions = [a if take else b["final_action"]
                       for a,take,b in zip(raw,ref["use_mask"],body,strict=True)]
            if arm=="H":
                for a,r in zip(raw,old["routing"][k],strict=True):
                    check(r["background"] is None or r["background"]==a, f"History drift on {k}")
        else:
            actions = raw
        results[k] = score(k,rows,actions)
        results[k]["scores"] = values
        if arm=="H" and k in EVAL:
            check(results[k]["predictions"]==ref["predictions"], "Dispatch changed")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--output-dir",type=Path)
    args.add_argument("--output",type=Path)
    parser.add_argument("--device",choices=("mps","cpu"),required=True)
    options = parser.parse_args()
    if options.output_dir:
        return execute(options.output_dir.resolve(),NAME,Path(__file__).resolve(),options.device)
    torch.set_num_threads(2)
    times = {}
    data,pairs,old,gate = timed(times,"inputs",load)
    jobs = partitions(data["train"])
    support = {k:overlap(pairs["train"],pairs[k]) for k in EVAL}
    for col,val,seen,held in jobs:
        name = f"{col}-{val}"
        support[name] = overlap([pairs["train"][i] for i in seen],[pairs["train"][i] for i in held])
        support[name].update(fit=len(seen),classes=Counter(data["train"][i]["label"] for i in seen))
    check(not any(r["both"] for r in support.values()), "Same pair in fit and held")
    model,tok,sha,limit = timed(times,"load",load_cached_model,SNAPSHOT,options.device)
    check(old["model_sha256"]==sha==gate["model_sha256"], "Encoder drift")
    cache = {}
    def encode(keys):
        return encoded(model,tok,keys,cache,options.device,limit)
    timed(times,"first_batch",encode,pairs["train"][:BATCH_SIZE])
    cache.clear()
    vectors = {k:timed(times,"warm_"+k,representations,parts,encode) for k,parts in pairs.items()}
    results = {}
    for arm in VIEWS:
        scores = timed(times,"fit_"+arm,train_scores,arm,data["train"],jobs,vectors)
        results[arm] = evaluate(arm,scores,data,old,gate)
        print(arm,*[r["correct"] for r in results[arm].values()])
    info = {}
    for k,rows in data.items():
        info[k] = [dict(id=r["id"],family=r["scenario_family_id"],request=r["request_id"],gold=r["label"],
                        task=panel_hash(q),history=panel_hash(h),present=bool(h),
                        **{j:r[j] for j in ("domain","fold","source","is_focus","projected_subtask_id") if j in r})
                   for r,(q,h) in zip(rows,pairs[k],strict=True)]
    write(options.output,dict(scope="R21 frozen action readout and replay of R11 masks, synthetic development.",
          plan_sha256=digest(PLAN),code_sha256=digest(Path(__file__)),sources=SOURCES,model_sha256=sha,
          device=str(next(model.parameters()).device),precision=str(next(model.parameters()).dtype),
          readout="CPU float64",ridge=RIDGE_PENALTY,batch_size=BATCH_SIZE,unique_encodings=len(cache),
          inputs={k:panel_hash(v) for k,v in pairs.items()},support=support,metadata=info,
          labels=list(LABELS),timing_seconds=times,results=results))


if __name__=="__main__":
    main()
