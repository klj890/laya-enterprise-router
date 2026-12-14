"""Replay R30 binary and three-way decisions, paired effects and measured times."""
from pathlib import Path
import argparse
import random
import numpy as np

import semantic_recovery as study
from semantic_recovery import (old, PLAN, PREV, LOCK, EVAL, PANELS, ARMS, language, sigmoid,
                               load, write, require, sha, panel_hash)
from run_context_applicability import OLD
from audit_factor_readouts import evaluate, paired, latency


def binary(meta,x):
    target = np.array([m["gold"]!="clarify" for m in meta])
    q,f = np.asarray(x).T
    require(len(f)==len(meta) and np.isfinite(x).all(),"Binary alignment")
    return dict(correct=int(((f>=0)==target).sum()),negative=int((~target).sum()),
                missed=int(((f>=0)&~target).sum()),extra=int(((f<0)&target).sum()),
                q_correct=int(((q>=0)==target).sum()),switch_up=int(((q<0)&(f>=0)).sum()),
                switch_down=int(((q>=0)&(f<0)).sum()))


def language_metrics(meta,choices,x=None,logit=False):
    require([r["kind"] for r in meta]==list(old.KINDS)*12 and
            all(len({m["family"] for m in meta[i:i+9]})==1 for i in range(0,108,9)),"Family order")
    ok = np.array([m["gold"]==a for m,a in zip(meta,choices,strict=True)]).reshape(12,9)
    out = dict(by_kind=dict(zip(old.KINDS,ok.sum(axis=0).tolist())),
               paired=int((ok[:,5]&ok[:,8]).sum()),kept=int(ok[:,:5].all(axis=1).sum()))
    if x is not None:
        q,s = np.asarray(x).T.reshape(2,12,9)
        require(np.array_equal(q[:,5],q[:,8]) or np.allclose(q[:,5],q[:,8],atol=1e-4),"Last query drift")
        out.update(binary_pair=int(((s[:,5]<0)&(s[:,8]>=0)).sum()),
                   history=int(((q[:,8]<0)&(s[:,8]>=0)).sum()),
                   readable=int((s[:,:5]>=0).sum()),restored=int((s[:,8]>=0).sum()))
        if logit:
            p = np.clip(sigmoid(s[:,:5]),1e-12,1-1e-12)
            a,b = p[:,:1],p[:,1:]
            out["kl"] = float(np.mean(a*np.log(a/b)+(1-a)*np.log((1-a)/(1-b))))
    return out


def route(base,x):
    return ["clarify" if f<0 else a for a,(_,f) in zip(base,x,strict=True)]


def quality(root):
    prev = study.verify()
    run = load(root/"fit.json")
    require(run["plan"]==sha(PLAN) and run["code"]==sha(study.__file__) and run["prior"]==LOCK
            and run["device"]=="mps" and run["dimension"]==768,"R30 fit drift")
    rows,prompts,parts,pairs = study.prepare()
    for k,ix in parts.items():
        ref = run["training"][k]
        require(ref["ids"]==[rows[i]["id"] for i in ix] and
                ref["hash"]==panel_hash([prompts[i] for i in ix]),"Training drift")
    labels = load(OLD/"local-labels.json")
    previous = load(PREV/"results.json")
    panels = {}
    for name in PANELS:
        scores = run["panels"][name]
        require(scores["hash"]==panel_hash(pairs[name]) and scores["present"]==[bool(h) for q,h in pairs[name]]
                and set(scores["values"])==set(ARMS),"Input drift")
        meta = [r for r in labels if r["panel"]==name]
        if name=="language":
            meta = previous["language"]["rows"]
            require([(m["id"],m["family"],m["kind"],m["gold"]) for m in meta]==
                    [(i,r["family"],r["kind"],r["action"]) for i,r in enumerate(language())],"Changed probes")
            meta = [dict(m,panel=name,request=m["id"]) for m in meta]
        require(len(meta)==len(pairs[name]),"Panel length")
        out = dict(ids=[m["id"] for m in meta],binary={})
        for k,v in scores["values"].items():
            out["binary"][k] = binary(meta,v)
        panels[name] = out
        if name not in (*EVAL,"language"):
            continue
        if name=="language":
            base = [m["W"] for m in meta]
            gates = [m["gate"] for m in meta]
        else:
            rr = prev["panels"][name]
            require([r["id"] for r in rr]==out["ids"],"Order changed")
            base,gates = map(list,zip(*(old.action(r,"W") for r in rr)))
            require(base==previous["quality"]["panels"][name]["actions"]["W"],"W drift")
        actions = dict(W=base,**{k:route(base,x) for k,x in scores["values"].items()})
        if name=="language":
            actions["native"] = [m["native"] for m in meta]
            out["language"] = {k:language_metrics(meta,v,scores["values"].get(k),k in ARMS and k.endswith("L"))
                               for k,v in actions.items()}
        out.update(actions=actions,gates=gates,metrics={k:evaluate(meta,v,gates if k!="native" else [False]*len(v))
                                                      for k,v in actions.items()})
        if name=="independent":
            out["paired"] = {k:paired(meta,base,v,v) for k,v in actions.items()}
    return panels


def timing(root,panels):
    fit = load(root/"fit.json")
    meta = [r for r in load(OLD/"local-labels.json") if r["panel"]=="independent"]
    groups = {}
    for i,r in enumerate(meta):
        groups.setdefault(r["request"],[]).append(i)
    timing = {}
    p = panels["independent"]
    for arm in ("W","DR","DL"):
        timing[arm] = []
        for rep in range(2):
            r = load(root/f"{arm}-{rep}.json")
            require((r["arm"],r["rep"],r["device"])==(arm,rep,"mps") and r["binary"]==fit["binary"]
                    and r["heads"]==load(PREV/"fit.json")["heads"]
                    and r["code"]==sha(Path(__file__).with_name("time_semantic_recovery.py")),"Timing provenance")
            hot = list(groups.values())
            warm = hot[:5]
            random.Random(2801+rep).shuffle(hot)
            items = [[i] for i in range(336)] if rep==0 else []
            random.Random(2803).shuffle(items)
            for key,indices in dict(warm=warm,hot=hot,items=items).items():
                require(indices==[v["indices"] for v in r[key]],"Request order")
                for v in r[key]:
                    require(v["answers"]==[[p["actions"][arm][i],p["gates"][i]] for i in v["indices"]],
                            "Measured prediction drift")
            timing[arm].append(dict(start=r["start"],load=r["load"],first_ms=r["warm"][0]["seconds"]*1000,
                rss=r["rss"],driver=max(v["driver"] for key in ("warm","hot","items") for v in r[key]),
                hot=latency([v["seconds"] for v in r["hot"]]),
                items=latency([v["seconds"] for v in r["items"]]) if items else None))
    return timing


def ablations(root,panels):
    raw = load(root/"fit.json")["panels"]
    labels = load(OLD/"local-labels.json")
    result = {}
    for name in (*EVAL,"language"):
        p = panels[name]
        meta = [m for m in labels if m["panel"]==name]
        if name=="language":
            meta = [dict(m,request=m["id"]) for m in load(PREV/"results.json")["language"]["rows"]]
        base = p["actions"]["W"]
        result[name] = {}
        for arm in ARMS:
            result[name][arm] = {}
            for mode in ("Q","G","full"):
                x = [(q,s if mode=="full" or (mode=="G" and gate) else q)
                     for (q,s),gate in zip(raw[name]["values"][arm],p["gates"],strict=True)]
                pred = route(base,x)
                m = evaluate(meta,pred,p["gates"])
                if mode=="full":
                    require(pred==p["actions"][arm],"Full replay")
                if name=="language":
                    m["paired"] = language_metrics(meta,pred)["paired"]
                if name=="independent":
                    for focus,key in [(True,"focus"),(False,"anchors")]:
                        changes = [(a==r["gold"],b==r["gold"]) for a,b,r in zip(base,pred,meta,strict=True)
                                   if bool(r.get("is_focus"))==focus]
                        m[key].update(gains=sum(not a and b for a,b in changes),
                                      losses=sum(a and not b for a,b in changes))
                result[name][arm][mode] = m
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    a = parser.parse_args()
    panels = quality(a.root)
    write(a.root/"results.json",dict(panels=panels,timing=timing(a.root,panels),followup=ablations(a.root,panels)))

