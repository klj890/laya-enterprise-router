"""R26 local reconstruction, using only predicted masks for the automatic comparison."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

from audit_consumer_decisions import latency
from audit_decision_diagnostics import read_rows,route
from build_object_isolation import PRIOR, OLD, LOCK, PLAN, prior
from compare_consumer_decisions import load
from object_isolation_metrics import score, truth
from replay_context_studies import write
from run_consumer_decisions import require,sha,WEIGHTS
from run_object_isolation import validate, REQUESTS, ENGINE
from tabulate_consumer_decisions import server_check


def check(root):
    prior()
    plan=load(root/"design.json")
    require(plan["plan"]==sha(PLAN) and plan["builder"]==sha(Path(__file__).with_name("build_object_isolation.py"))
            and plan["source"]==LOCK and plan["mapping"]==sha(root/"local-map.json")
            and plan["requests"]==sha(root/"requests26.json")==REQUESTS,"Design drift")
    folder=root/"r26"
    rec=load(folder/"run.json")
    calls=load(root/"requests26.json")
    rows=read_rows(folder/"predictions.jsonl")
    refs=load(root/"local-map.json")
    require(len(rows)==len(calls)==rec["completed"]==plan["calls"]==3768 and rec["status"]=="ok"
            and rec["requests"]==REQUESTS and rec["runner"]==sha(Path(__file__).with_name("run_object_isolation.py"))
            and rec["server_sha256"]==rec["engine"]==ENGINE and rec["weights"]==WEIGHTS["flash"]
            and sha(folder/"predictions.jsonl")==rec["predictions"] and len(rec["warmup"])==5,"Run drift")
    require(len(refs)==len({r["index"] for r in refs})==432 and
            {i for ref in refs for order in ref["orders"] for ids in order.values() for i in ids}==set(range(len(rows))),
            "Mapping coverage")
    server_check((folder/"server.txt").read_text(),rec["warmup"]+rows)
    gpu=[int(l.split(",")[1]) for l in (folder/"gpu.csv").read_text().splitlines() if l.strip()]
    require(len(gpu)>2 and max(gpu)<=12288,"Resource drift")
    old=read_rows(PRIOR/"r25/predictions.jsonl")
    key=lambda c:json.dumps(c,ensure_ascii=False)
    refdata={key(c):v for c,v in zip(load(PRIOR/"requests.json"),old,strict=True)}
    matched=changed=0
    diff=0
    for i,(c,r) in enumerate(zip(calls,rows,strict=True)):
        require(r["index"]==i and r["choice"]==validate(r["p"],list(c["questions"]["probe"]["criteria"]))
                and math.isfinite(r["seconds"]) and r["seconds"]>0,"Output drift")
        if key(c) in refdata:
            base=refdata[key(c)]
            matched+=1
            changed+=r["choice"]!=base["choice"]
            diff=max(diff,max(abs(v-base["p"][k]) for k,v in r["p"].items()))
    # 64 x 3 N questions, 32 x 2 C questions, 72 x 2 focus questions, both orders.
    require(matched==2*(64*3+32*2+72*2),"Unexpected number of shared requests")
    return rows,refs,dict(matched=matched,changed=changed,max_delta=diff,peak_mib=max(gpu),samples=len(gpu),
                          first_ms=rec["warmup"][0]["seconds"]*1000,load_s=rec["load_seconds"],
                          speed=latency([r["seconds"] for r in rows]),seconds=rec["wall_seconds"])


def mask(pred):
    return sum(1<<i for i,x in enumerate(pred) if x=="yes")


def pick(answer):
    return {"a":0,"b":1,"unknown":None}[answer]


def summary(rows):
    groups=defaultdict(list)
    families=defaultdict(list)
    hits=Counter()
    for r in rows:
        hit=r["gold"]==r["action"]
        groups[r["request"]].append(hit)
        families[r["family"]].append(hit)
        hits["correct"]+=hit
        hits["focus" if r["focus"] else "other"]+=hit
    return dict(total=len(rows),correct=hits["correct"],whole=sum(all(v) for v in groups.values()),
                families=sum(all(v) for v in families.values()),focus=hits["focus"],other=hits["other"],
                bins={str(k):sum(all(v) for v in groups.values() if len(v)==k) for k in (2,4,8)},
                confusion=Counter(r["gold"]+"_"+r["action"] for r in rows))


def compare(a,b):
    require([v["id"] for v in a]==[v["id"] for v in b],"Unpaired rows")
    pairs=list(zip(a,b,strict=True))
    out={}
    for name,keep in (("all",lambda x:True),("focus",lambda x:x.get("focus")),("other",lambda x:not x.get("focus"))):
        flags=[int(r["action"]==l["gold"])-int(l["action"]==l["gold"]) for l,r in pairs if keep(l)]
        out[name]=dict(gained=flags.count(1),lost=flags.count(-1))
    return out


def audit(root):
    from validate_context_sources import natural,archived
    archived()
    data,refs,telemetry=check(root)
    meta=load(OLD/"local-labels.json")
    direct=read_rows(OLD/"flash-l4/predictions.jsonl")
    cases={"N-"+c["family"]+"-"+c["variant"]:c for c in natural.panel(natural.DEVELOPMENT)}
    outputs={}
    for rev,order in enumerate(("normal","reverse")):
        panels=defaultdict(lambda:defaultdict(list))
        diagnostics=defaultdict(list)
        for ref in refs:
            i=ref["index"]
            m=meta[i]
            panel=m["panel"]
            r=ref["orders"][rev]
            gs=[data[j]["choice"] for j in r["gates"]]
            bits=mask(gs)
            full=(1<<len(gs))-1
            require(len(r["selector"])==full+1,"Mask missing")
            methods={"full":full,"auto":bits,"task":0}
            if panel=="N_dev":
                methods.update(oracle=ref["oracle"],names=ref["names"],rules_only=full^ref["oracle"])
            proof=[data[j]["choice"]=="yes" for j in r["proof"]]
            times=[data[j]["seconds"] for j in r["proof"]]
            cost=sum(data[j]["seconds"] for j in r["gates"])
            entry=dict(index=i,mask=bits,all_mask=full,gate_cost=cost,selected=bits.bit_count())
            if panel=="N_dev":
                entry.update(oracle=ref["oracle"],names=ref["names"])
            for method,subset in methods.items():
                s=data[r["selector"][subset]]
                overhead=cost if method=="auto" else 0.
                if panel=="N_dev":
                    obj=pick(s["choice"])
                    case=cases[m["id"]]
                    require(m["gold"]==case["label"],"Reference mismatch")
                    result=truth(case,obj,proof)
                    needed=0. if obj is None else times[obj]
                else:
                    require(panel in ("C_dev","independent"),"Unexpected study panel")
                    bound=s["choice"]=="yes"
                    result=dict(id=m["id"],family=m["family"],request=m["request"],gold=m["gold"],
                                focus=m.get("is_focus",False),bound=bound,sufficient=proof[0],
                                action=route(bound,proof[0]))
                    needed=times[0] if bound else 0.
                    if method=="full":
                        raw={k:v for k,v in result.items() if k not in ("bound","sufficient")}
                        panels[panel]["direct"].append({**raw,"action":direct[i]["choice"]})
                record=dict(**result,index=i,mask=subset,serial=overhead+s["seconds"]+sum(times),
                            conditional=overhead+s["seconds"]+needed)
                panels[panel][method].append(record)
            diagnostics[panel].append(entry)
        result={}
        for panel,methods in panels.items():
            rec={}
            for k,rr in methods.items():
                stats=score(rr) if panel=="N_dev" else summary(rr)
                if k!="direct":
                    stats.update(serial=latency([r["serial"] for r in rr]),
                                 conditional=latency([r["conditional"] for r in rr]))
                rec[k]=stats
            diag=diagnostics[panel]
            gates=dict(n=len(diag),empty=sum(v["mask"]==0 for v in diag),
                       kept_all=sum(v["mask"]==v["all_mask"] for v in diag))
            if panel=="N_dev":
                for name in ("mask","names"):
                    gates[name]=dict(exact=sum(v[name]==v["oracle"] for v in diag),
                                     missed=sum((v["oracle"]&~v[name]).bit_count() for v in diag),
                                     extra=sum((v[name]&~v["oracle"]).bit_count() for v in diag))
            result[panel]=dict(metrics=rec,gates=gates,
                               paired=compare(methods["full"],methods["auto"]),records=methods)
        outputs[order]=result
    return dict(telemetry=telemetry,orders=outputs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    write(args.output,audit(args.root))
