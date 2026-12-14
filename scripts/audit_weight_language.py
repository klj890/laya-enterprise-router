"""R29 local-only reconstruction. Never opens historical test or challenge files."""
import argparse
from collections import defaultdict
import random

from weight_language import *
from audit_factor_readouts import evaluate, latency, paired
from run_context_applicability import OLD


def quality(fit,labels):
    old=load(PRIOR/"results.json")
    folds=fit["folds"]
    require(len(folds)==len({r["id"] for r in folds})==192 and
            len({r["family"] for r in folds})==len({(r["family"],r["fold"]) for r in folds})==24
            and Counter(r["fold"] for r in folds)=={i:32 for i in range(6)},"Fold isolation")
    def assess(part):
        meta=[dict(gold=r["gold"],family=r["family"],request=r["id"]) for r in part]
        return {k:evaluate(meta,[LABELS[int(np.argmax(r[k]))] for r in part],[False]*len(part))
                for k in ARMS}
    cv=assess(folds)
    for k in ("Q","Center"):
        require(cv[k]==old["folds"]["all"][k],"Old CV disagreement")
    focus_ids=set(next(r["ids"] for r in load(R27/"templates.json")["by_task"]
                       if r["task"]=="请对其中一份清单注明，两份可用清单均未被选中。"))
    panels={}
    for name in EVAL:
        rows=fit["panels"][name]
        meta=[m for m in labels if m["panel"]==name]
        require([r["id"] for r in rows]==[m["id"] for m in meta],"Panel order")
        active=[action(r,"W")[1] for r in rows]
        pred={k:[action(r,k)[0] for r in rows] for k in ARMS}
        baseline=old["panels"][name]
        require(active==baseline["gate"] and all(pred[k]==baseline["actions"][k+"_Joint"]
                for k in ("Q","Center")),"Control mismatch")
        stats={k:evaluate(meta,v,active) for k,v in pred.items()}
        if name=="independent":
            affected={m["request"] for m in meta if m["id"] in focus_ids}
            require(len(affected)==30,"Request count")
            for k,v in pred.items():
                grouped=defaultdict(list)
                for m,a in zip(meta,v,strict=True):
                    grouped[m["request"]].append(m["gold"]==a)
                stats[k].update(contains=sum(all(g) for req,g in grouped.items() if req in affected),
                                other=sum(all(g) for req,g in grouped.items() if req not in affected))
        panels[name]=dict(metrics=stats,actions=pred,vs_center=paired(meta,pred["Center"],pred["W"],pred["W"]))
    return dict(cv=cv,folds=[assess([r for r in folds if r["fold"]==i]) for i in range(6)],panels=panels)


def check_time(v,fit):
    require(v["heads"]==fit["heads"] and v["code"]==sha(Path(__file__).with_name("time_weight_language.py"))
            and v["device"]=="mps","Time source drift")


def diagnostic(root,fit):
    record=load(root/"language-0.json")
    check_time(record,fit)
    data=language()
    rows=[]
    ids=list(range(len(data)))
    random.Random(2901).shuffle(ids)
    for i,p in zip(ids,record["observations"],strict=True):
        n,l=p["native"],p["linear"]
        require(n["index"]==l["index"]==i and l["present"]==bool(data[i]["h"]) and
                all(action(l,k)[0]==l["choices"][k] for k in ARMS),"Probe mismatch")
        r=data[i]
        rows.append(dict(id=i,family=r["family"],kind=r["kind"],gold=r["action"],
                         native=n["native"],**l["choices"],gate=action(l,"W")[1],
                         native_s=n["seconds"],linear_s=l["seconds"]))
    rows.sort(key=lambda x:x["id"])
    groups=defaultdict(dict)
    for r in rows:
        groups[r["family"]][r["kind"]]=r
    require(len(groups)==12 and all(set(g)==set(KINDS) for g in groups.values()),"Family drift")
    report={}
    for key in ("native",*ARMS):
        def hit(r):
            return r[key]==r["gold"]
        by_kind={}
        for k in KINDS:
            pairs=[(g["clean"],g[k]) for g in groups.values()]
            by_kind[k]=dict(correct=sum(hit(r) for _,r in pairs),flip=sum(c[key]!=r[key] for c,r in pairs),
                lost=sum(hit(c) and not hit(r) for c,r in pairs),gained=sum(not hit(c) and hit(r) for c,r in pairs),
                matrix=Counter(r["gold"]+"_"+r[key] for _,r in pairs))
        report[key]=dict(by_kind=by_kind,
            correct=sum(hit(r) for r in rows),whole=sum(all(hit(r) for r in g.values()) for g in groups.values()),
            preserved=sum(all(hit(g[k]) for k in KINDS[:5]) for g in groups.values()),
            both=sum(hit(g["missing"]) and hit(g["restored"]) for g in groups.values()),
            clarify_extra=sum(r["gold"]!="clarify" and r[key]=="clarify" for r in rows),
            clarify_missed=sum(r["gold"]=="clarify" and r[key]!="clarify" for r in rows),
            bad_skip=sum(r["gold"]=="retrieve" and r[key]=="skip" for r in rows))
    timing={a:{k:latency([r[a+"_s"] for r in rows if k=="all" or r["kind"]==k])
               for k in ("all",*KINDS)} for a in ("native","linear")}
    return dict(rows=rows,metrics=report,timing=timing)


def timing(root,fit,labels):
    meta=[r for r in labels if r["panel"]=="independent"]
    ref=fit["panels"]["independent"]
    groups=defaultdict(list)
    for i,m in enumerate(meta):
        groups[m["request"]].append(i)
    def stats(rows,arm):
        drift=Counter()
        calls=sequences=items=0
        for row in rows:
            indices=row["indices"]
            n=len(indices)
            selected=sum(ref[i]["present"] and ref[i]["T"]>=0 for i in indices)
            sizes={"serial":[2]*n,"eager":[2*n],"lazy":[n]+([selected] if selected else [])}
            require(row["sizes"]==sizes[arm],"Forward count mismatch")
            calls+=len(row["sizes"])
            sequences+=sum(row["sizes"])
            items+=n
            for i,(pred,g) in zip(indices,row["answers"],strict=True):
                choice,mask=action(ref[i],"W")
                drift.update(action=int(pred!=choice),gate=int(g!=mask))
        t=latency([r["seconds"] for r in rows])
        return dict(**t,items_s=items/t["total_s"],calls=calls,sequences=sequences,drift=drift)
    out={}
    for arm in ("serial","eager","lazy"):
        runs=[]
        for rep in (0,1):
            v=load(root/f"{arm}-{rep}.json")
            check_time(v,fit)
            order=list(groups.values())
            require([r["indices"] for r in v["warm"]]==order[:5],"Warmup drift")
            random.Random(2801+rep).shuffle(order)
            ids=list(range(len(meta))) if not rep else []
            random.Random(2803).shuffle(ids)
            require(v["arm"]==arm and v["rep"]==rep and [r["indices"] for r in v["hot"]]==order and
                    [r["indices"] for r in v["items"]]==[[i] for i in ids],"Timing order drift")
            samples=v["warm"]+v["hot"]+v["items"]
            runs.append(dict(load=v["load"],first=v["warm"][0]["seconds"]*1000,rss=v["rss"]/2**30,
                         driver=max(r["driver"] for r in samples)/2**30,hot=stats(v["hot"],arm),
                         items=stats(v["items"],arm) if ids else None,
                         buckets={str(n):stats([r for r in v["hot"] if len(r["indices"])==n],arm)
                                  for n in (2,4,8)}))
        out[arm]=runs
    return out


def audit(root):
    verify()
    fit=validate_heads(root)
    labels=load(OLD/"local-labels.json")
    return dict(quality=quality(fit,labels),language=diagnostic(root,fit),timing=timing(root,fit,labels))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    write(args.output,audit(args.root))
