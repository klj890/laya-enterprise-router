"""Optimistic bounds for a fixed base plus a clarification-only decision, not candidate predictions."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_context_record import check, read
from audit_long_studies import verify
from enterprise_router.protocol import final_action_metrics, gate_results
from replay_context_studies import ROOT, digest, write

PLAN = ROOT / "docs/plans/2026-12-12-clarification-ceiling.md"
PROTOCOL = ROOT / "reports/evaluation-protocol-v3.json"


def bounds(base, parts, folds, thresholds):
    rows = base["predictions"]
    check(len(rows) == len({p["id"] for p in rows}) == base["total"], "ID drift")
    groups, requests, kinds, reasons = defaultdict(list), defaultdict(list), defaultdict(Counter), defaultdict(list)
    optimistic = []
    for r, used, clauses, fold in zip(rows, base["use_mask"], parts, folds, strict=True):
        a, y = r["final_action"], r["gold_action"]
        options = [a, a if used else "clarify"]
        correct = [int(x == y) for x in options]
        possible = max(correct)
        groups[fold, "".join(clauses)].append((r["id"], correct))
        requests[r["request_id"]].append(possible)
        for name in ("gold/"+y, "execution/"+r["execution"]):
            kinds[name].update(total=1, correct=possible, base_correct=correct[0])
        if not possible:
            reason = ("history_locked" if used else "clarify_only")+"/"+y+"_as_"+a
            reasons[reason].append(r["id"])
        # A row-wise witness for simultaneous maximal class recall, preserving mistakes that cannot be repaired.
        optimistic.append(dict(r, final_action=y if possible else a))
    buckets = defaultdict(Counter)
    for hits in requests.values():
        buckets[str(len(hits))].update(correct=int(all(hits)), total=1)
    conflict, best = [], 0
    for group in groups.values():
        per_action = [sum(pair[1][d] for pair in group) for d in (0, 1)]
        maximum = max(per_action)
        best += maximum
        loss = sum(max(pair[1]) for pair in group)-maximum
        if loss:
            conflict.append(dict(ids=[pair[0] for pair in group], counts=per_action, loss=loss))
    metrics = final_action_metrics(optimistic)
    gates = {k: v for k, v in thresholds.items() if k in
             ("retrieve_recall", "skip_correct", "clarify_recall", "skip_rag_misfire", "skip_wrong_clarify",
              "clarify_rag_misfire", "nonrag_rag_misfire")}
    overall = sum(b["correct"] for b in buckets.values())
    if "request_completion" in base:
        prefix = "long_request_exact_completion_"
        for suffix, value in [("overall", overall/len(requests))] + [
                (k+"_tasks", v["correct"]/v["total"]) for k, v in buckets.items()]:
            metrics[prefix+suffix] = dict(estimate=value)
            gates[prefix+suffix] = thresholds[prefix+suffix]
    item = sum(sum(v) for v in requests.values())
    check(best <= item and item == len(rows)-sum(map(len, reasons.values())), "Inconsistent bound")
    return dict(total=len(rows), base_correct=base["correct"], F47_item=item, F47_request=overall,
                requests=len(requests), buckets=buckets, support=kinds, impossible=reasons,
                F48_item=best, distinct_inputs=len(groups), conflicts=conflict,
                max_recall_witness=metrics, witness_gates=gate_results(metrics, gates))


def audit():
    study, log = verify("clause-evidence", "")
    first, original = verify("missing-arguments", "")
    base = first["results"]["base"]
    threshold = read(PROTOCOL)["thresholds"]
    results = {}
    for k, panel in base.items():
        folds = study["coverage_folds"] if k == "coverage" else [None]*panel["total"]
        result = bounds(panel, study["clauses"][k], folds, threshold)
        for arm in study["results"].values():
            score = arm[k]
            check(score["correct"] <= result["F48_item"], "Candidate exceeds visible-input bound")
            if "whole" in score:
                check(score["whole"]["correct"] <= result["F47_request"], "Candidate exceeds request bound")
            for pred, ref, used in zip(score["predictions"], panel["predictions"], panel["use_mask"], strict=True):
                check(pred["id"] == ref["id"] and pred["gold_action"] == ref["gold_action"]
                      and (pred["final_action"] == ref["final_action"] or
                           (not used and pred["final_action"] == "clarify")), "Action outside F21")
        results[k] = result
    return dict(scope="Post hoc upper bounds within fixed F21, no model deployment or threshold selection.",
                code_sha256=digest(Path(__file__)), plan_sha256=digest(PLAN), protocol_sha256=digest(PROTOCOL),
                baseline_sha256=original["result_sha256"], panel_sha256=log["result_sha256"], panels=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    write(args.output, result)
    for k, r in result["panels"].items():
        print(k, r["F47_item"], r["F48_item"], r["F47_request"], r["buckets"],
              {name: i["correct"] for name, i in r["support"].items() if name.startswith("gold/")})
