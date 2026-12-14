"""R25 local-only scoring. Physical requests are mapped back to original family units."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from audit_consumer_decisions import latency
from build_decision_diagnostics import check_old, PLAN, OLD, MANIFEST
from compare_consumer_decisions import contrast, load
from replay_context_studies import write
from run_consumer_decisions import LABELS, WEIGHTS, sha, require
from run_decision_diagnostics import validate, ENGINE, REQUESTS
from tabulate_consumer_decisions import server_check


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(root):
    check_old()
    design = load(root/"design.json")
    require(design["source"]==MANIFEST and design["plan"]==sha(PLAN)
            and design["builder"]==sha(Path(__file__).with_name("build_decision_diagnostics.py"))
            and design["mapping"]==sha(root/"local-map.json")
            and design["requests"]==sha(root/"requests.json")==REQUESTS,"Design mismatch")
    calls, refs = load(root/"requests.json"),load(root/"local-map.json")
    require(len(calls)==design["calls"]==4499 and Counter(v["arm"] for v in refs)==design["counts"]
            and set(v["call"] for v in refs)==set(range(len(calls))),"Mapping coverage")
    folder = root/"r25"
    rec = load(folder/"run.json")
    require(rec["runner"]==sha(Path(__file__).with_name("run_decision_diagnostics.py"))
            and rec["weights"]==WEIGHTS["flash"] and rec["engine"]==rec["server_sha256"]==ENGINE
            and rec["requests"]==REQUESTS and rec["completed"]==len(calls) and rec["status"]=="ok"
            and rec["predictions"]==sha(folder/"predictions.jsonl") and len(rec["warmup"])==5,"Run drift")
    rows = read_rows(folder/"predictions.jsonl")
    server_check((folder/"server.txt").read_text(), rec["warmup"]+rows)
    for i,(c,r) in enumerate(zip(calls,rows,strict=True)):
        q, = c["questions"].values()
        require(i==r["index"] and r["choice"]==validate(r["p"],list(q["criteria"]))
                and math.isfinite(r["seconds"]) and r["seconds"]>0,"Output drift")
    original = load(OLD/"inputs.json")
    old = read_rows(OLD/"flash-l4/predictions.jsonl")
    for i, d in enumerate(original):
        require(calls[i]["state"]==d["state"] and refs[i]["arm"]=="full" and refs[i]["call"]==i
                and refs[i]["row"]==i and old[i]["index"]==i,"Baseline order drift")
    gpu = [int(l.split(",")[1]) for l in (folder/"gpu.csv").read_text().splitlines() if l.strip()]
    require(len(gpu)>2 and max(gpu)<=12288,"GPU guard")
    report = dict(calls=len(calls),observations=len(refs),gpu_max_mib=max(gpu),samples=len(gpu),
                  start=rec["start"],finish=rec["finish"],load_seconds=rec["load_seconds"],
                  first_ms=1000*rec["warmup"][0]["seconds"],wall_seconds=rec["wall_seconds"],
                  actions_changed=sum(a["choice"]!=b["choice"] for a,b in zip(old,rows[:len(old)],strict=True)),
                  max_probability_delta=max(abs(r["p"][k]/sum(r["p"].values())-p)
                      for o,r in zip(old,rows[:len(old)],strict=True) for k,p in zip(LABELS,o["p"],strict=True)),
                  short=latency([r["seconds"] for r in rows[:240]]),
                  diagnostics=latency([r["seconds"] for r in rows[1518:]]))
    table = {}
    for v in refs:
        key = v["row"],v["arm"],v["reverse"]
        require(key not in table,"Duplicate observation")
        i = v["call"]
        table[key] = (v["gold"],rows[i]["choice"],v["family"],i)
    for (idx,name,rev),(g,a,f,i) in table.items():
        if rev:
            g0,_,f0,j = table[idx,name,False]
            require((g0,f0)==(g,f) and calls[i]["state"]==calls[j]["state"]
                    and list(calls[i]["questions"]["probe"]["criteria"].items())==
                    list(calls[j]["questions"]["probe"]["criteria"].items())[::-1],"Unmatched reversal")
    return report,table,rows


def paired_actions(items):
    """Rows are family, reference, original decision, intervention decision."""
    result = contrast([(f,a==g,b==g) for f,g,a,b in items])
    result["same"] = sum(a==b for _,_,a,b in items)
    result["confusion"] = {g:Counter(b for _,y,_,b in items if y==g) for g in LABELS}
    return result


def ablations(meta, table, rows):
    panels = defaultdict(list)
    for m in meta:
        panels[m["panel"]].append(m)
        if m["panel"]=="independent":
            panels["focus" if m["is_focus"] else "anchor"].append(m)
    result = {}
    for key, group in panels.items():
        result[key] = {}
        for arm in (("task","han","shape") if key in ("short","long") else ("task",)):
            items, idxs, requests = [], set(), defaultdict(list)
            for m in group:
                i, g = m["index"],m["gold"]
                gold,a,f,_ = table[i,"full",False]
                g2,b,f2,j = table[i,arm,False]
                require(gold==g2==g and f==f2==m["family"],"Reference drift")
                items.append((f,g,a,b))
                idxs.add(j)
                requests[m["request"]].append((f,a==g,b==g))
            r = paired_actions(items)
            r["distinct_inputs"]=len(idxs)
            if key in ("long","independent","direct"):
                by_request = []
                for entries in requests.values():
                    families,x,y = zip(*entries,strict=True)
                    require(len(set(families))==1,"Split family")
                    by_request.append((families[0],all(x),all(y)))
                r["whole"] = contrast(by_request)
            result[key][arm]=r
    return result


def both(values):
    """Input rows are gold, ordinary and reversed semantic decisions."""
    v = [(g,a,b) for g,a,b in values if g is not None]
    return dict(total=len(v),positive=sum(a==g for g,a,_ in v),reverse=sum(b==g for g,_,b in v),
                changed=sum(a!=b for _,a,b in v),joint=sum(a==g==b for g,a,b in v),
                by_gold={label:dict(total=sum(g==label for g,_,_ in v),
                                    positive=sum(a==g==label for g,a,_ in v),
                                    reverse=sum(b==g==label for g,_,b in v))
                         for label in sorted({g for g,_,_ in v})})


def route(bound, sufficient):
    if not bound:
        return "clarify"
    return "skip" if sufficient else "retrieve"


def lookup(selected, rules):
    if selected=="unknown":
        return "clarify"
    return route(True,rules[{"a":0,"b":1}[selected]]=="yes")


def actions(m, table, reverse):
    i = m["index"]
    def value(q):
        return table[i,q,reverse][:2]
    b,x = value("bound")
    s,y = value("enough")
    require((b=="no")== (s is None) and route(b=="yes",s=="yes")==m["gold"],"Factor gold mismatch")
    out = dict(direct=table[i,"full",False][1],
               staged=route(x=="yes",y=="yes"),true_B=route(b=="yes",y=="yes"),
               true_S=route(x=="yes",(s if s is not None else y)=="yes"))
    if m["panel"]=="N_dev":
        u,z = value("object")
        truth,pred = zip(value("rule_0"),value("rule_1"),strict=True)
        require(lookup(u,truth)==m["gold"],"Rule gold mismatch")
        out.update(indexed=lookup(z,pred),true_object=lookup(u,pred),true_rules=lookup(z,truth))
    return out


def panel_scores(group, table, reverse):
    decisions = [actions(m,table,reverse) for m in group]
    report = {}
    for method in decisions[0]:
        baseline = {"true_B":"staged","true_S":"staged","true_object":"indexed",
                    "true_rules":"indexed"}.get(method,"direct")
        cases = [(m["family"],m["gold"],a[baseline],a[method])
                 for m,a in zip(group,decisions,strict=True)]
        r = paired_actions(cases)
        r["baseline"]=baseline
        families,grid,by_variant = defaultdict(list),defaultdict(list),defaultdict(list)
        for m,(_,g,_,a) in zip(group,cases,strict=True):
            families[m["family"]].append(g==a)
            if "variant" in m:
                v = m["variant"]
                by_variant[v].append(g==a)
                if "_rule_" in v:
                    grid[m["family"]].append(g==a)
        r["whole"]=sum(all(h) for h in families.values())
        r["families"]=len(families)
        r["by_variant"]={k:sum(h) for k,h in by_variant.items()}
        if grid:
            require(len(grid)==8 and all(len(v)==4 for v in grid.values()),"Grid drift")
            r["core"]=sum(all(h) for h in grid.values())
        report[method]=r
    return report


def analyse(meta, table):
    probes,panels = {},{}
    for key in ("C_dev","N_dev","focus","valid"):
        if key=="valid":
            ids = [idx for idx,q,v in table if q=="valid" and not v]
            names=["valid"]
        else:
            group = [m for m in meta if m["panel"]==key or
                     (key=="focus" and m["panel"]=="independent" and m["is_focus"])]
            ids = [m["index"] for m in group]
            names = ["bound","enough"] + (["object","rule_0","rule_1"] if key=="N_dev" else [])
            panels[key]={name:panel_scores(group,table,rev) for rev,name in enumerate(("normal","reverse"))}
        probes[key]={}
        for q in names:
            probes[key][q]=both([(table[i,q,False][0],table[i,q,False][1],table[i,q,True][1]) for i in ids])
    return probes,panels


def audit(root):
    replay,table,rows=verify(root)
    meta=load(OLD/"local-labels.json")
    views=ablations(meta,table,rows)
    probes,panels=analyse(meta,table)
    return dict(replay=replay,views=views,probes=probes,panels=panels)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    write(args.output,audit(args.root))
