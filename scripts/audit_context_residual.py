"""Recompute R21 from saved logits, fixed masks and prior decisions without loading either encoder."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

from audit_context_record import check, recount, read
from audit_long_studies import verify, deltas
from audit_three_way_reopening import LABELS, decide
from replay_context_studies import compare, digest, write
from validate_context_transfer import examples, panel_hash


def bound(rows, mask):
    groups = defaultdict(list)
    blocked = []
    for r,keep in zip(rows,mask,strict=True):
        possible = keep or r["gold_action"]==r["final_action"]
        if not possible:
            blocked.append(r["id"])
        groups[r["request_id"]].append(possible)
    buckets = defaultdict(Counter)
    for hits in groups.values():
        buckets[str(len(hits))].update(total=1,correct=int(all(hits)))
    return dict(selected=sum(mask),max_items=len(rows)-len(blocked),max_requests=sum(map(all,groups.values())),
                buckets=buckets,locked_errors=blocked)


def summarize(rows, meta, actions):
    hits, by_family, by_topic = Counter(),defaultdict(list),defaultdict(Counter)
    for r,m,a in zip(rows,meta,actions,strict=True):
        check((r["id"],r["gold_action"],r["request_id"])==(m["id"],m["gold"],m["request"]),"Drift")
        correct = m["gold"]==a
        topic = m.get("source",m.get("domain","n/a"))
        by_topic[topic].update(total=1,correct=int(correct))
        hits.update(total=1,correct=int(correct))
        by_family[m["family"]].append((a,m["gold"],topic))
    full = 0
    pairs = defaultdict(Counter)
    for family in by_family.values():
        all_correct = all(a==g for a,g,_ in family)
        full += all_correct
        if len({t for a,g,t in family})==1:
            by_topic[family[0][2]].update(groups=1,all_correct=int(all_correct))
        if len(family)==2:
            (a,g,_),(b,h,_) = family
            pairs["switch" if g!=h else "stable"].update(total=1,both_correct=int(all_correct),changed=int(a!=b))
    return dict(items=hits,groups=len(by_family),all_correct=full,topics=by_topic,pairs=pairs)


def audit():
    x,first = verify("context-residual","")
    y,second = verify("context-residual","-repeat")
    n = compare(x,y)
    check(n==6*(1422+216) and x["labels"]==LABELS,"Expected R21 predictions")
    old,gate = [verify(k,"") for k in ("context-dispatch","evidence-gate")]
    for key,(_,log) in zip(("context-dispatch","evidence-gate"),(old,gate),strict=True):
        check(x["sources"][key]==log["result_sha256"],"Reference changed")
    train = examples()
    check(panel_hash(train)==old[0]["context_sha256"],"Supervision drift")
    check([(r["id"],r["label"],r["fold"],r["source"]) for r in train]==
          [(r["id"],r["gold"],r["fold"],r["source"]) for r in x["metadata"]["train"]],"Training split drift")
    for field in ("fold","source"):
        for val in {r[field] for r in train}:
            seen,held = [[r for r in train if (r[field]==val)==flag] for flag in (False,True)]
            for key in ("id","conversation_id","scenario_family_id","request_id"):
                check(not {r[key] for r in seen}.intersection(r[key] for r in held),"Leaked identity")
            check(len(held)==x["support"][f"{field}-{val}"]["n"],"Support mismatch")
    refs = gate[0]["results"]
    bounds = {k:bound(r["predictions"],refs["both"][k]["use_mask"]) for k,r in refs["body"].items()}
    tables = {}
    for arm,panels in x["results"].items():
        tables[arm] = {}
        for k,score in panels.items():
            counts = recount(score)
            rows = score["predictions"]
            meta = x["metadata"][k if k in bounds else "train"]
            raw = [decide(v) for v in score["scores"]]
            final = [r["final_action"] for r in rows]
            if k in bounds:
                check(x["inputs"][k]==gate[0]["input_sha256"][k],"Input drift")
                body = refs["body"][k]["predictions"]
                mask = refs["both"][k]["use_mask"]
                deltas(refs["body"][k],score)
                check(not any(used and not r["present"] for r,used in zip(meta,mask,strict=True)), "Empty history")
                check(final==[a if take else r["final_action"] for a,take,r in zip(raw,mask,body,strict=True)],"Route")
                check(counts["correct"]<=bounds[k]["max_items"],"F65 mismatch")
                if "whole" in score:
                    check(score["whole"]["correct"]==sum(b["correct"] for b in counts["whole_requests"].values())
                          <=bounds[k]["max_requests"],"Whole request bound")
                if arm=="H":
                    check(rows==refs["both"][k]["predictions"],"R11 mismatch")
                    check(all(not m["present"] or p["background"]==a for p,a,m in
                              zip(old[0]["routing"][k],raw,meta,strict=True)), "Historical actions differ")
            else:
                check(raw==final,"Unexpected change")
            item = dict(counts=counts,raw=summarize(rows,meta,raw),routed=summarize(rows,meta,final),
                        vs_H=deltas(x["results"]["H"][k],score))
            if k=="free":
                check(item["routed"]["pairs"]==score["pairs"],"Free contrast mismatch")
            if k=="independent":
                item["damage"] = [r["id"] for r,m,b in zip(rows,meta,body,strict=True)
                                  if not m["is_focus"] and b["final_action"]==r["gold_action"]!=r["final_action"]]
            tables[arm][k]=item
    decisions = {}
    for arm,panels in tables.items():
        pair = panels["free"]["routed"]["pairs"]
        ref = tables["H"]["free"]["routed"]["pairs"]
        decisions[arm] = dict(switch=pair["switch"]["both_correct"]>ref["switch"]["both_correct"],
                              stable=pair["stable"]["both_correct"]>=ref["stable"]["both_correct"],
                              whole=x["results"][arm]["independent"]["whole"]["correct"]>=
                              x["results"]["H"]["independent"]["whole"]["correct"],
                              damage=len(panels["independent"]["damage"])<=len(tables["H"]["independent"]["damage"]))
    return dict(code=digest(Path(__file__)),original=first["result_sha256"],repeat=second["result_sha256"],
                records=n,upper=bounds,tables=tables,criteria=decisions,main=all(decisions["HI"].values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    x = audit()
    write(args.output,x)
    print(x["records"],x["criteria"]["HI"])

