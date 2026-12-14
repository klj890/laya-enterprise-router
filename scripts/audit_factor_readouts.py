"""Reconstruct R28 ablations and paired timing from the recorded outputs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random

from run_factor_readouts import factors
from audit_context_applicability import metrics, paired, latency, decision
from factor_readouts import *
from run_context_applicability import write, read_rows, EVAL

BODY=("Q","Raw","Center","P")
HISTORY=("H","Joint","CN","BS")


def evaluate(meta,pred,keep):
    m=metrics(meta,pred,keep)
    m["clarify_missed"]=sum(r["gold"]=="clarify" and a!="clarify" for r,a in zip(meta,pred))
    m["clarify_extra"]=sum(r["gold"]!="clarify" and a=="clarify" for r,a in zip(meta,pred))
    return m


def selection(r):
    a=actions(r)
    return {q+"_"+h:a[h if gate(r) else q] for q in BODY for h in HISTORY}


def folds(rows):
    require(len(rows)==len({r["id"] for r in rows})==192 and
            Counter(r["fold"] for r in rows)=={i:32 for i in range(6)},"Fold coverage")
    require(len({r["family"] for r in rows})==len({(r["family"],r["fold"]) for r in rows})==24,
            "Split template")
    def assess(rr):
        meta=[dict(gold=r["gold"],family=r["family"],request=r["id"]) for r in rr]
        return {k:evaluate(meta,[actions(r["scores"])[k] for r in rr],[False]*len(rr)) for k in BODY}
    return dict(all=assess(rows),individual=[assess([r for r in rows if r["fold"]==i]) for i in range(6)])


def probes(run,labels):
    bound,sufficient,rules=factors("dev")
    out={}
    start=0
    for name in ("C_dev","N_dev"):
        rows=run["scores"][name]
        meta=[m for m in labels if m["panel"]==name]
        require([r["id"] for r in rows]==[m["id"] for m in meta],"Probe order")
        b,s=bound[start:start+len(rows)],sufficient[start:start+len(rows)]
        start+=len(rows)
        require(all(m["gold"]==("clarify" if not i else "skip" if j else "retrieve")
                    for m,i,j in zip(meta,b,s,strict=True)),"Development factors")
        pred={k:[actions(r)[k] for r in rows] for k in HISTORY}
        stats={k:evaluate(meta,v,[True]*len(meta)) for k,v in pred.items()}
        def component(key,targets):
            pairs=[(r[key]>=0,t) for r,t in zip(rows,targets,strict=True) if t is not None]
            return dict(correct=sum(a==t for a,t in pairs),n=len(pairs),
                        false_positive=sum(a and not t for a,t in pairs),
                        false_negative=sum(not a and t for a,t in pairs))
        out[name]=dict(B=component("B",b),S=component("S",s),metrics=stats,actions=pred)
        if name=="N_dev":
            for k,v in pred.items():
                for part,mark in (("one","_rule_"),("expired","withdrawn_only"),("unknown","unselected")):
                    sub=[a==m["gold"] for m,a in zip(meta,v) if mark in m["variant"]]
                    stats[k][part]=dict(n=len(sub),correct=sum(sub))
    vr=run["rules"]
    require(start==len(bound) and len(vr)==len(rules)==24,"Factor support")
    out["V"]=dict(valid=sum(p>=0 and y for p,(_,_,y) in zip(vr,rules)),
                  expired=sum(p<0 and not y for p,(_,_,y) in zip(vr,rules)))
    return out


def quality(root):
    check()
    run=load(root/"local.json")
    require(run["plan"]==sha(PLAN) and run["source"]==LOCK and run["code"]==sha(Path(__file__).with_name("run_factor_readouts.py"))
            and run["common"]==sha(Path(__file__).with_name("factor_readouts.py")), "R28 source drift")
    prior=load(R27/"results.json")["panels"]
    labels=load(OLD/"local-labels.json")
    raw=read_rows(OLD/"laya-mps/predictions.jsonl")
    panels={}
    for k in EVAL:
        rr=run["scores"][k]
        meta=[m for m in labels if m["panel"]==k]
        require([r["id"] for r in rr]==[m["id"] for m in meta]==prior[k]["ids"],k)
        masks=[gate(r) for r in rr]
        candidates=[selection(r) for r in rr]
        preds={a:[v[a] for v in candidates] for a in candidates[0]}
        preds["native"]=[decision(raw[r["index"]]) for r in meta]
        require(preds["native"]==prior[k]["actions"]["native"],"Native drift")
        orig=prior[k]["actions"]["G"]
        differences=sum(a!=b for a,b in zip(preds["Q_H"],orig,strict=True))
        require(differences==0,"Reconstructed R27 does not match")
        stats={a:evaluate(meta,p,masks if a!="native" else [False]*len(meta)) for a,p in preds.items()}
        changes={a:paired(meta,preds[a],preds["P_BS"],preds["P_BS"]) for a in ("Q_H","native")}
        panels[k]=dict(metrics=stats,actions=preds,vs=changes,gate=masks,
                       raw_changes=sum(r["raw_changed"] for r in rr),replayed=len(orig))
    return dict(panels=panels,folds=folds(run["folds"]),probes=probes(run,labels))


def repetition(result):
    meta=[m for m in load(OLD/"local-labels.json") if m["panel"]=="independent"]
    groups=load(R27/"templates.json")["by_task"]
    repeated={name:set(next(r["ids"] for r in groups if r["task"]==text))
              for name,text in (("list","请对其中一份清单注明，两份可用清单均未被选中。"),
                                ("translate","将提供的短句『 已核对』译成英语。"))}
    require(all(len(v)==33 for v in repeated.values()),"Repeated group support")
    affected={r["request"] for r in meta if r["id"] in repeated["list"]}
    report={}
    for name,pred in result["panels"]["independent"]["actions"].items():
        grouped=defaultdict(list)
        for r,a in zip(meta,pred,strict=True):
            grouped[r["request"]].append(a==r["gold"])
        report[name]=dict(contains=sum(all(v) for k,v in grouped.items() if k in affected),
                          other=sum(all(v) for k,v in grouped.items() if k not in affected),
                          **{key:Counter(a for r,a in zip(meta,pred) if r["id"] in ids)
                             for key,ids in repeated.items()})
    return dict(requests=len(affected),arms=report)


def bench(root,result):
    meta=[m for m in load(OLD/"local-labels.json") if m["panel"]=="independent"]
    original=load(root/"local.json")
    targets=result["panels"]["independent"]["actions"]
    groups=defaultdict(list)
    for i,m in enumerate(meta):
        groups[m["request"]].append(i)
    timing={}
    for arm,key in (("native","native"),("r27","Q_H"),("r28","P_BS"),("center","Center_Joint")):
        timing[arm]=[]
        for rep in (0,1):
            v=load(root/f"{arm}-{rep}.json")
            if arm=="center":
                source=load(root/"center-0.json")["head"]
                require(v["extra"]==sha(PLAN.with_name(PLAN.stem+"-followup.md")),"Followup drift")
                code="time_factor_followup.py"
            else:
                source=sha(ROOT/"schema.json") if arm=="native" else original["artifacts"][arm]["sha"]
                code="time_factor_readouts.py"
            require(v["arm"]==arm and v["rep"]==rep and v["head"]==source and v["plan"]==sha(PLAN)
                    and v["device"]=="mps" and v["dtype"]=="float32" and v["common"]==original["common"]
                    and v["code"]==sha(Path(__file__).with_name(code)),"Benchmark drift")
            req=list(groups.values())
            require([r["indices"] for r in v["warmup"]]==req[:5],"Warmup mismatch")
            random.Random(2801+rep).shuffle(req)
            items=list(range(len(meta))) if rep==0 else []
            random.Random(2803).shuffle(items)
            require([r["indices"] for r in v["requests"]]==req and
                    [r["indices"] for r in v["items"]]==[[i] for i in items],"Order drift")
            def stats(rows):
                t=latency([r["seconds"] for r in rows])
                pred=[(i,p) for r in rows for i,p in zip(r["indices"],r["pred"],strict=True)]
                return dict(**t,items_s=len(pred)/t["total_s"],
                            drift=sum(p!=targets[key][i] for i,p in pred),
                            correct=sum(p==meta[i]["gold"] for i,p in pred))
            all_rows=v["warmup"]+v["requests"]+v["items"]
            summary=dict(load=v["model_load"]+v["head_load"],first_ms=v["warmup"][0]["seconds"]*1000,
                         rss=v["rss_bytes"]/2**30,driver=max(r["driver"] for r in all_rows)/2**30,
                         requests=stats(v["requests"]),items=stats(v["items"]) if items else None,
                         bins={str(n):stats([r for r in v["requests"] if len(r["indices"])==n])
                               for n in (2,4,8)})
            timing[arm].append(summary)
    return timing


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--quality-only",action="store_true")
    args=p.parse_args()
    report=quality(args.root)
    report["repetition"]=repetition(report)
    if not args.quality_only:
        report["timing"]=bench(args.root,report)
    write(args.output,report)
