"""R19 post hoc: reconstruct paired interventions by text, then test the single-winner constraint."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_context_record import check, read
from audit_long_studies import verify
from replay_context_studies import EVIDENCE, ROOT, digest, write
from sufficiency_panel import rows, parse
from validate_short_evidence_binding import panel_hash

PLAN = ROOT / "docs/plans/2026-12-12-record-counterfactual.md"
AUDIT = EVIDENCE / "record-alignment-audit-2026-12-12.json"


def matching(original, modified):
    first = original["state"]
    second = modified["state"]
    check(first[1:] == second[1:], "Query or assistant changed")
    target, _, a = parse(first[0]["content"],first[-1]["content"])
    _, _, b = parse(second[0]["content"],second[-1]["content"])
    check(list(a) == list(b), "Object or order drift")
    check(target in a and original["target"] == modified["target"] in ("a","b"), "Unknown target")
    alt, = set(a)-{target}
    owner, other = (target,alt) if original["target"] == "a" else (alt,target)
    check(a[owner] == b[owner] and a[other] != b[other], "Uncontrolled record change")
    check((a[other][0] == b[other][0]) == (modified["case"] == "missing"), "Unexpected field change")
    check(original["label"] == "skip" and modified["label"] ==
          ("skip" if modified["target"] == "a" else "retrieve"), "Unexpected labels")


def paired(data, aligned, predictions, arm):
    groups = defaultdict(dict)
    for r, log, p in zip(data,aligned,predictions,strict=True):
        check(p["id"]==r["id"] and p["gold_action"]==r["label"], "Misaligned reference")
        if r["target"] != "none":
            key = (r["scenario_family_id"],r["reverse"],r["paraphrase"])
            groups[key][r["case"],r["target"]] = (r,log,p["final_action"])
    check(len(groups) == 128 and all(len(g)==10 for g in groups.values()), "Paired scope")
    transitions = defaultdict(Counter)
    witness = []
    for group in groups.values():
        ra,la,aa = group["both","a"]
        rb,lb,ab = group["both","b"]
        check(ra["state"][:-1]==rb["state"][:-1] and la["names"] == lb["names"] and
              len(la["names"])==2 and all(len(t)==1 for t in la["names"]) and
              la["lexical"] == lb["lexical"] and la["semantic"] == lb["semantic"], "Conditions differ")
        check(la["target"]!=lb["target"] and sorted([la["target"],lb["target"]])==sorted(la["names"]),
              "Different target set")
        if arm in "DEF":
            scores = la["lexical" if arm=="D" else "semantic"]
            tie = scores[0] == scores[1]
            flags = [r["z"][arm][0] for r in (la,lb)]
            check(sum(flags)==1+tie, "F59 mismatch")
            pred = ["skip" if hit else "retrieve" for hit in flags]
            transitions["both"].update(ties=int(tie),hits=sum(flags),both_correct=int(aa==ab=="skip"),
                                       correct=int(aa=="skip")+int(ab=="skip"),
                                       overrides=sum(a!=b for a,b in zip(pred,(aa,ab),strict=True)))
        for key in ("a_only","near","missing"):
            ma,_,pa = group[key,"a"]
            mb,_,pb = group[key,"b"]
            matching(ra,ma)
            matching(rb,mb)
            stay = aa==pa=="skip"
            switch = ab=="skip" and pb=="retrieve"
            transitions[key].update(total=1,stay=int(stay),switch=int(switch),joint=int(stay and switch),
                                    changed=int(ab!=pb),modified_retrieve=int(pb=="retrieve"))
            witness.append(dict(ids=[r["id"] for r in (ra,ma,rb,mb)],actions=[aa,pa,ab,pb]))
    return dict(summary=transitions, ledger=witness)


def inventory(x):
    counts, support = defaultdict(Counter), defaultdict(lambda:defaultdict(set))
    for k in ("data-v3","long_train","binding_train","contexts","coverage"):
        for row,log in zip(x["metadata"][k],x["alignment"][k],strict=True):
            names = log["names"]
            counts[f"{k}/{len(names)}/{bool(log['target'])}"][row["gold"]] += 1
            if len(names) == 2 and log["target"]:
                support[row["history"]][tuple(log["target"])].add(row["gold"])
    quoted = {k: Counter(name for r in x["alignment"][k] for group in r["names"] for name in group)
              for k in ("long_train","long")}
    eligible = [v for v in support.values() if len(v) >= 2]
    return dict(counts=counts, multi_target_histories=len(eligible), quoted=quoted,
                two_skip=sum(sum("skip" in ys for ys in v.values())>=2 for v in eligible))


def audit():
    study,log = verify("record-alignment","")
    data = rows()
    check(log["result_sha256"]==read(AUDIT)["original"] and
          panel_hash(data)==study["inputs"]["structured"], "Input drift")
    results = {arm:paired(data, study["alignment"]["structured"], panels["structured"]["predictions"],arm)
               for arm,panels in study["results"].items()}
    return dict(code=digest(Path(__file__)),plan=digest(PLAN),audit=digest(AUDIT),inventory=inventory(study),
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    out = audit()
    write(args.output,out)
    for arm,r in out["results"].items():
        print(arm, *(tuple(v.get(k) for k in ("switch","stay","joint")) for i,v in r["summary"].items()
                     if i!="both"),dict(r["summary"].get("both",{})))

