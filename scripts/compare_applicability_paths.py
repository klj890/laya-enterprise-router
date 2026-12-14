"""Post hoc R27: fixed Laya dispatch, swap one branch at a time."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_context_applicability import OLD, load, write, require, metrics, route, sha


def split(qh, dh, qb, db):
    return dict(task=(dh-qh+db-qb)/2, background=(qb-qh+db-dh)/2,
                interaction=db-dh-qb+qh, total=db-qh)


def failure(meta, predicted, keep):
    blocked = defaultdict(set)
    wrong, support = Counter(), Counter()
    for m,p,g in zip(meta,predicted,keep,strict=True):
        branch = "background" if g else "task"
        key = branch+"_"+m["execution"]
        support[key] += 1
        if p != m["gold"]:
            blocked[m["request"]].add(branch)
            wrong[key] += 1
    return dict(support=support,wrong=wrong,
                blocked=Counter("+".join(sorted(v)) for v in blocked.values()))


def study(root):
    historical = OLD.parent/"evidence-gate-2026-12-12/results.json"
    require(sha(historical)=="5097a0692ff338e5fa274640530f31080e25ea368032fa49fb98e34d373d8e91",
            "Historical scores changed")
    old = load(historical)["results"]["both"]["independent"]
    meta = [m for m in load(OLD/"local-labels.json") if m["panel"]=="independent"]
    local = load(root/"local.json")["scores"]["independent"]
    scores = load(root/"results.json")
    own = scores["panels"]["independent"]
    require(own["ids"]==[m["id"] for m in meta]==[r["id"] for r in old["predictions"]]
            ==[r["id"] for r in local], "Unaligned material")
    keep = [route(r)[2] for r in local]
    agreement = Counter(f"{int(a)}_{int(b)}" for a,b in zip(keep,old["use_mask"],strict=True))
    out = {}
    for order, ref in scores["d3"].items():
        paths = {}
        for x,a in (("Q",own["actions"]["Q"]),("D",ref["direct"]["actions"])):
            for y,b in (("H",own["actions"]["H"]),("B",ref["full"]["actions"])):
                pred = [j if g else i for i,j,g in zip(a,b,keep,strict=True)]
                paths[x+y] = dict(actions=pred, metrics=metrics(meta,pred,keep), **failure(meta,pred,keep))
        require(paths["QH"]["actions"]==own["actions"]["G"]
                and paths["DB"]["actions"]==ref["G"]["actions"], "Endpoint mismatch")
        out[order] = dict(paths=paths, attribution=split(*(paths[k]["metrics"]["passed"]
                                                          for k in ("QH","DH","QB","DB"))))
    return dict(agreement=agreement, prior=old["whole"], orders=out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    write(args.output,study(args.root))
