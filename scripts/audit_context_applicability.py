"""R27 offline score reconstruction. Choice logic receives no evaluation metadata."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_consumer_decisions import latency, decision
from run_context_applicability import (verify, sha, load, write, read_rows, require, OLD, PRIOR,
                                       LOCK, PLAN, EVAL, LABELS)
from validate_crossed_evidence_relevance import pair_metrics, multi_metrics


def route(r):
    def pick(scores):
        require(len(scores)==3 and np.isfinite(scores).all(), "Bad scores")
        return LABELS[int(np.argmax(scores))]
    require(np.isfinite([r["t"], r["j"]]).all(), "Bad margins")
    q, h = pick(r["q"]), pick(r["h"])
    available = r["present"]
    t = available and r["t"] >= 0
    both = t and r["j"] >= 0
    return dict(Q=q, H=h if available else q, T=h if t else q, G=h if both else q), t, both


def metrics(meta, pred, keep):
    require(len(meta)==len(pred)==len(keep)>0, "Missing rows")
    by_req, by_fam = defaultdict(list), defaultdict(list)
    focus, other, errors = Counter(), Counter(), Counter()
    for m,a,on in zip(meta,pred,keep,strict=True):
        require(a in LABELS, "Unexpected action")
        correct = m["gold"] == a
        by_req[m["request"]].append(correct)
        by_fam[m["family"]].append(correct)
        if not correct:
            errors[m["gold"]+"_"+a] += 1
        group = focus if m.get("is_focus") else other
        group.update(n=1, selected=int(on), correct=int(correct))
    out = dict(n=len(meta), correct=len(meta)-sum(errors.values()), errors=errors,
               passed=sum(all(x) for x in by_req.values()), requests=len(by_req),
               bins={str(n):sum(all(v) for v in by_req.values() if len(v)==n)
                     for n in sorted({len(v) for v in by_req.values()})},
               complete=sum(all(v) for v in by_fam.values()), families=len(by_fam), selected=sum(keep))
    if focus:
        out.update(focus=focus, anchors=other)
    return out


def paired(meta, direct, alternative, routed):
    groups = defaultdict(list)
    owners = {}
    gains, losses = [], []
    for m,a,b,c in zip(meta,direct,alternative,routed,strict=True):
        gold, req = m["gold"], m["request"]
        require(c in (a,b) and owners.setdefault(req,m["family"])==m["family"], "Invalid pair")
        groups[req].append((gold==a, gold in (a,b), gold==c))
        if (gold==a) != (gold==c):
            (gains if gold==c else losses).append(m["id"])
    changes = defaultdict(list)
    gained, lost, ceiling, both_wrong = [], [], 0, 0
    for req, rows in groups.items():
        a, possible, c = (all(col) for col in zip(*rows))
        ceiling += possible
        both_wrong += sum(not v[1] for v in rows)
        changes[owners[req]].append(int(c)-int(a))
        if a != c:
            (gained if c else lost).append(req)
    out = dict(gained=gained,lost=lost, item_gained=gains,item_lost=losses, ceiling=ceiling,
               both_wrong=both_wrong,delta=(len(gained)-len(lost))/len(groups))
    if meta[0]["panel"]=="independent":
        require(len(changes)==24 and all(len(x)==3 for x in changes.values()), "Family sampling")
        effects = np.array([sum(changes[k])/3 for k in sorted(changes)])
        means = np.random.default_rng(2701).choice(effects,(10000,24)).mean(axis=1)
        out["interval"] = np.quantile(means,[.025,.975]).tolist()
    return out


def panel(meta, scores, raw):
    ids = [r["id"] for r in scores]
    require(ids==[m["id"] for m in meta] and len(set(ids))==len(meta), "Misaligned scores")
    values, task, both = zip(*(route(r) for r in scores))
    preds = {k:[v[k] for v in values] for k in ("Q","H","T","G")}
    preds["native"] = [decision(raw[m["index"]]) for m in meta]
    preds["native_G"] = [h if use else a for h,a,use in zip(preds["H"],preds["native"],both)]
    masks = dict(T=task, G=both, native_G=both, H=[r["present"] for r in scores])
    stats = {k:metrics(meta,p,masks.get(k,[False]*len(meta))) for k,p in preds.items()}
    pairs = {a+"_"+c: paired(meta,preds[a],preds[b],preds[c]) for a,b,c in (
        ("Q","H","G"),("Q","H","T"),("native","H","native_G"),("native","G","G"),
        ("native","Q","Q"))}
    return dict(metrics=stats,pairs=pairs,actions=preds,ids=ids), dict(T=task,G=both)


def transfer(meta, masks):
    old = load(PRIOR/"results.json")
    out = {}
    for order, panels in old["orders"].items():
        records = panels["independent"]["records"]
        for method in ("direct","full"):
            require([(r["id"],r["gold"]) for r in records[method]] ==
                    [(m["id"],m["gold"]) for m in meta], "d3 mismatch")
        a,b = [[r["action"] for r in records[k]] for k in ("direct","full")]
        arms = dict(direct=[False]*len(a), full=[True]*len(a), **masks)
        out[order] = {}
        for arm,keep in arms.items():
            pred = [y if use else x for x,y,use in zip(a,b,keep,strict=True)]
            out[order][arm] = dict(metrics=metrics(meta,pred,keep),calls=len(a)+sum(keep),
                                   pairs=paired(meta,a,b,pred),actions=pred)
    return out

def validate(run):
    require(run["prior"]==LOCK and run["plan"]==sha(PLAN) and run["labels"]==list(LABELS)
            and run["runner"]==sha(Path(__file__).with_name("run_context_applicability.py"))
            and run["model"]==load(OLD/"laya-mps/run.json")["weights"], "Protocol drift")
    hot = run["hot"]
    require(len(hot)==336 and len(run["warmup"])==5 and len(run["smoke"])==8, "Timing support")
    base = run["scores"]["independent"]
    return dict(latency=latency([r["seconds"] for r in hot]),
                action_changes=sum(route(a)[0]["G"]!=route(b)[0]["G"] for a,b in zip(base,hot,strict=True)),
                gate_changes=sum(route(a)[2]!=route(b)[2] for a,b in zip(base,hot,strict=True)))


def audit(root):
    verify()
    run, repeat = [load(root/name) for name in ("local.json","repeat.json")]
    timings = [validate(v) for v in (run,repeat)]
    require(all(run[k]==repeat[k] for k in ("pairs","targets","fit_inputs","model","device","encoder")),
            "Repetition mismatch")
    diff = Counter()
    for k,rows in run["scores"].items():
        for r,s in zip(rows,repeat["scores"][k],strict=True):
            require(r.get("id")==s.get("id"), "Repeat order")
            diff["score_rows"] += r!=s
            diff["decisions"] += route(r)!=route(s)
    meta = load(OLD/"local-labels.json")
    raw = read_rows(OLD/"laya-mps/predictions.jsonl")
    require(all(m["index"]==p["index"]==i for i,(m,p) in enumerate(zip(meta,raw,strict=True))),
            "Native order")
    panels, d3 = {}, {}
    for k in EVAL:
        subset = [m for m in meta if m["panel"]==k]
        panels[k],masks = panel(subset,run["scores"][k],raw)
        if k=="independent":
            d3 = transfer(subset,masks)
    checks = {}
    for k,func in (("crossed_dev",pair_metrics),("multi",multi_metrics)):
        scores = run["scores"][k]
        checks[k] = {a:func([r["t"] if a=="T" else min(r["t"],r["j"]) for r in scores],threshold=0.)
                     for a in ("T","G")}
    historic = OLD.parent/"evidence-gate-2026-12-12/results.json"
    require(sha(historic)=="5097a0692ff338e5fa274640530f31080e25ea368032fa49fb98e34d373d8e91",
            "Historical scores changed")
    corrections = {}
    for name,probe in load(historic)["probes"].items():
        corrected = multi_metrics(probe["multi_scores"], threshold=0.)
        changed = {k:[probe["multi"][k],v] for k,v in corrected.items() if v!=probe["multi"][k]}
        require(set(changed) <= {"both_required_rank_above_distractors","complete_request_ranking"},
                "Other historical scores changed")
        corrections[name] = changed
    return dict(timing=timings,repeat=diff,panels=panels,d3=d3,diagnostics=checks,
                historical_ranking_corrections=corrections)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    write(args.output,audit(args.root))
