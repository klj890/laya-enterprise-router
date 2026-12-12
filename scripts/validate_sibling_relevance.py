"""R22: frozen selection over siblings. No training, new items, or inference."""
import argparse
from collections import Counter,defaultdict
from math import fsum,isfinite
from pathlib import Path

from audit_context_record import check, recount
from audit_long_studies import deltas, verify
from audit_three_way_reopening import decide
from replay_context_studies import ROOT, digest, write
from validate_context_residual import score
from validate_crossed_evidence_relevance import multipassage_pairs
from validate_short_evidence_binding import panel_hash

PLAN = ROOT/"docs/plans/2026-12-12-sibling-relevance.md"
SIGNALS = ("both","task_cos","expanded","cos_crossed")
RULES = ("point","top","capped","relative","conservative")


def choose(scores, rule):
    check(rule in RULES and scores and all(isfinite(v) for v in scores),"Invalid competition")
    if len(scores)==1 or rule=="point":
        return [s>=0 for s in scores]
    if rule in ("top","capped"):
        best = max(scores)
        return [s==best and (rule=="top" or s>=0) for s in scores]
    center = fsum(scores)/len(scores)
    return [s>center and (rule=="relative" or s>=0) for s in scores]


def route(metadata, scores, rule):
    by_input = defaultdict(list)
    flags = [False]*len(metadata)
    for i,(r,s) in enumerate(zip(metadata,scores,strict=True)):
        if r["present"]:
            by_input[r["request"],r["history"]].append(i)
    for group in by_input.values():
        winners = choose([scores[i] for i in group],rule)
        for i,take in zip(group,winners,strict=True):
            flags[i] = take
    return flags


def multi(values, rule):
    check(len(values)==64,"Expected 8 requests, 2 tasks and 4 passages")
    expected = [[True,True,False,False],[True,False,True,False]]
    result = Counter()
    records = []
    for start in range(0,len(values),8):
        columns = [[values[start+j],values[start+4+j]] for j in range(4)]
        winners = [choose(scores,rule) for scores in columns]
        actual = list(map(list,zip(*winners,strict=True)))
        tie = columns[0][0]==columns[0][1]
        shared = all(winners[0])
        if rule=="top":
            check(shared==tie,"Unexpected top retention")
        if rule=="capped":
            check(not shared or tie,"Unexpected capped retention")
        if rule in ("relative","conservative"):
            check(not shared,"Unexpected centered retention")
        result.update(shared_both=int(shared), shared_kept=sum(winners[0]), ties=int(tie),
                      irrelevant_both_rejected=int(not any(winners[3])), irrelevant_rejected=2-sum(winners[3]),
                      exact_tasks=sum(x==y for x,y in zip(actual,expected,strict=True)),
                      exact_requests=int(actual==expected))
        records.append(actual)
    return dict(counts=result,selected=records)


def summary(meta, flags, base, actions):
    hits = defaultdict(list)
    counts = Counter()
    losses = []
    check(len(meta)==len(flags)==len(base)==len(actions),"Action alignment")
    for r,take,b,a in zip(meta,flags,base,actions,strict=True):
        kind = "focus" if r["is_focus"] else "anchor"
        ok = a==r["gold"]
        counts[kind+"_total"] += 1
        counts[kind+"_used"] += take
        counts[kind+"_hits"] += ok
        hits[r["request"]].append(ok)
        if b==r["gold"] and not ok:
            losses.append(r["id"])
            counts[kind+"_damage"] += 1
        counts[kind+"_gain"] += b!=r["gold"] and ok
    counts["whole"] = sum(map(all,hits.values()))
    counts["requests"] = len(hits)
    return dict(counts=counts,losses=losses)


def panel(meta, raw, body, old, rule, k):
    rows = body["predictions"]
    check([m["id"] for m in meta]==[p["id"] for p in rows],"Metadata order")
    base = [p["final_action"] for p in rows]
    margins = old["gate_margins"]
    flags = route(meta,margins,rule)
    actions = [h if take else a for h,take,a in zip(raw,flags,base,strict=True)]
    data = [dict(m,label=m["gold"],request_id=m["request"],scenario_family_id=m["family"],
                 expected_execution=r["execution"]) for m,r in zip(meta,rows,strict=True)]
    # These diagnostics only require the fixed rows, not the original state text.
    metric = score("other" if k=="binding" else k,data,actions)
    metric["use_mask"] = flags
    metric["vs_point"] = deltas(old,metric)
    recount(metric)
    if rule=="point":
        check(old["use_mask"]==flags and metric["predictions"]==old["predictions"],"Old gate replay")
    if k=="independent":
        check(len(set(r["request"] for r in meta))==72 and
              Counter(r["request"] for r in meta if r["is_focus"])==
              {r["request"]:1 for r in meta},"Unexpected focal support")
        metric["full"] = summary(meta,flags,base,actions)
        ids = [i for i,r in enumerate(meta) if not r["is_focus"]]
        def subset(vals):
            return [vals[i] for i in ids]
        restricted = subset(meta)
        kept = route(restricted,subset(margins),rule)
        decisions = [h if take else b for h,take,b in zip(subset(raw),kept,subset(base),strict=True)]
        metric["removed"] = dict(**summary(restricted,kept,subset(base),decisions),use_mask=kept,
                                  actions=decisions,ids=[m["id"] for m in restricted])
        check(metric["full"]["counts"]["whole"]==metric["whole"]["correct"] and
              metric["removed"]["counts"]["anchor_total"]==264,"Ablation support")
    return metric


def compute():
    study,run = verify("context-residual","")
    gate,prior = verify("evidence-gate","")
    check(run["result_sha256"]=="97d98e32291392e4383b52dbd4c18e7e0f1018531c17cc741120a95d99e9a0fa" and
          prior["result_sha256"]=="5097a0692ff338e5fa274640530f31080e25ea368032fa49fb98e34d373d8e91","Source drift")
    check(panel_hash(multipassage_pairs())==gate["input_sha256"]["multi"],"Different passage order")
    results,probes = {},{}
    for signal in SIGNALS:
        old = gate["results"][signal]
        for rule in RULES:
            arm = signal+"/"+rule
            results[arm] = {}
            for k,body in gate["results"]["body"].items():
                check(study["inputs"][k]==gate["input_sha256"][k],"Projection changed")
                raw = [decide(s) for s in study["results"]["H"][k]["scores"]]
                results[arm][k] = panel(study["metadata"][k],raw,body,old[k],rule,k)
            probe = gate["probes"][signal]
            probes[arm] = multi(probe["multi_scores"],rule)
            if rule=="point":
                for new,original in [("shared_kept","shared_passage_kept"),
                                     ("irrelevant_rejected","same_item_distractor_dropped"),
                                     ("exact_tasks","exact_task_sets"),("exact_requests","exact_request_sets")]:
                    check(probes[arm]["counts"][new]==probe["multi"][original],"Passage replay drift")
    a,b = (results["both/"+r]["independent"] for r in ("point","capped"))
    criteria = dict(whole=b["whole"]["correct"]>a["whole"]["correct"],
                    focus=b["focus"]["all_three_correct"]>=a["focus"]["all_three_correct"],
                    zero_damage=len(b["removed"]["losses"])<=len(a["removed"]["losses"]),
                    shared=probes["both/capped"]["counts"]["shared_both"]>=probes["both/point"]["counts"]["shared_both"])
    return dict(code=digest(Path(__file__)),plan=digest(PLAN),inputs=[run["result_sha256"],prior["result_sha256"]],
                results=results,probes=probes,criteria=criteria,main=all(criteria.values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = compute()
    write(args.output,result)
    print(result["criteria"],result["main"])

