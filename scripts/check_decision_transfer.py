"""Post hoc R25 check. A known focus position is privileged information."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

from audit_decision_diagnostics import actions, verify, load, OLD, latency, write, require


def check(root):
    _,table,rows=verify(root)
    meta=load(OLD/"local-labels.json")
    report={}
    for rev,order in enumerate(("normal","reverse")):
        entire=defaultdict(list)
        breakdown=Counter()
        timed=defaultdict(list)
        assignments=Counter()
        crossed=defaultdict(dict)
        for m in meta:
            i=m["index"]
            if m["panel"]=="independent":
                direct=table[i,"full",False][1]
                predicted=actions(m,table,rev)["staged"] if m["is_focus"] else direct
                entire[m["request"]].append(predicted==m["gold"])
                if m["is_focus"]:
                    breakdown[(m["gold"]+"_"+predicted)]+=1
                    timed["focus"].append(sum(rows[table[i,q,rev][3]]["seconds"] for q in ("bound","enough")))
            if m["panel"]=="N_dev":
                target,object_id=table[i,"object",rev][:2]
                assignments[target+"_to_"+object_id]+=1
                if "_rule_" in m["variant"]:
                    key = "a" if m["variant"].startswith("first_") else "b"
                    crossed[m["family"],target][key] = object_id
                timed["indexed"].append(sum(rows[table[i,q,rev][3]]["seconds"]
                                            for q in ("object","rule_0","rule_1")))
        require(len(entire)==72 and sum(breakdown.values())==72, "Focus drift")
        buckets={str(k):sum(all(g) for g in entire.values() if len(g)==k) for k in (2,4,8)}
        require(len(crossed)==16 and all(set(q)=={"a","b"} for q in crossed.values()),"Rule pair drift")
        changes=Counter()
        for (_,target),pair in crossed.items():
            other = "b" if target=="a" else "a"
            changes.update(total=1,changed=int(pair["a"]!=pair["b"]),
                           follows_rule=int(pair=={"a":"a","b":"b"}),
                           both_correct=int(pair["a"]==pair["b"]==target),
                           aligned_correct=int(pair[target]==target),
                           conflict_correct=int(pair[other]==target),
                           conflict_wrong_object=int(pair[other]==other),
                           conflict_unknown=int(pair[other]=="unknown"))
        report[order]=dict(known_focus_correct=sum(buckets.values()),by_size=buckets,rule_switch=changes,
                           focus=breakdown,objects=assignments,
                           projected_serial={k:latency(v) for k,v in timed.items()})
    report["failed_single_rule"]=[i for (i,name,rev),(truth,pred,_,_) in table.items()
                                  if name=="valid" and not rev and truth!=pred]
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    write(args.output,check(args.root))
