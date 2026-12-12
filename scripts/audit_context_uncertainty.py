"""Post hoc paired family intervals for the three predefined main contrasts."""
import argparse
from collections import defaultdict
from pathlib import Path

from audit_context_record import check, read
from audit_long_studies import verify
from audit_research_comparisons import group_interval
from replay_context_studies import EVIDENCE, digest, write


def contrast(meta, before, after, whole=False):
    by_request = defaultdict(list)
    for m,l,r in zip(meta,before["predictions"],after["predictions"],strict=True):
        for item in (l,r):
            check((m["id"],m["request"],m["gold"])==(item["id"],item["request_id"],item["gold_action"]),
                  "Pairing drift")
        by_request[m["request"] if whole else m["id"]].append(
            (m["family"],l["final_action"]==m["gold"],r["final_action"]==m["gold"]))
    families,controls,treated = [],[],[]
    for rows in by_request.values():
        check(len({v[0] for v in rows})==1,"Mixed family")
        families.append(rows[0][0])
        controls.append(all(v[1] for v in rows))
        treated.append(all(v[2] for v in rows))
    changes = [int(r)-int(l) for l,r in zip(controls,treated,strict=True)]
    return dict(before=sum(controls),after=sum(treated),gained=changes.count(1),lost=changes.count(-1),
                paired=group_interval(families,changes,bounded=False))


def main():
    a,first = verify("context-residual","")
    bpath = EVIDENCE/"sibling-relevance-2026-12-12.json"
    b = read(bpath)
    c,last = verify("context-sources","")
    results = {}
    for name,d,l,r in (("R21",a,"H","HI"),("R22",b,"both/point","both/capped"),("R23",c,"H/O","H/OCN")):
        rows = {}
        for k in (["fold","source"] if name=="R21" else [])+["short","free","independent","long"]:
            meta = a["metadata"]["train" if k in ("fold","source") else k]
            rows[k] = contrast(meta,d["results"][l][k],d["results"][r][k],k in ("independent","long"))
        results[name] = rows
    return dict(code=digest(Path(__file__)),inputs=[first["result_sha256"],digest(bpath),last["result_sha256"]],
                seed=20260928,iterations=10000,scope="Post hoc. F27b. Long panels by whole request.",results=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    write(args.output,main())
