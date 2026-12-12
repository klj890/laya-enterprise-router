"""Recount R17 decisions, apply F50 by request size, and audit oracle bounds offline."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from audit_context_record import check, read
from audit_long_studies import deltas, verify
from enterprise_router.protocol import final_action_metrics, gate_results
from replay_context_studies import EVIDENCE, ROOT, compare, digest, write
from verify_formula_records import summarize

LABELS = ["retrieve", "skip", "clarify"]
PROTOCOL = ROOT / "reports/evaluation-protocol-v3.json"
CEILING = EVIDENCE / "clarification-ceiling-2026-12-12.json"


def decide(scores):
    check(len(scores) == 3 and all(map(math.isfinite, scores)), "Invalid scores")
    return LABELS[scores.index(max(scores))]


def split(rows, previous):
    sizes = Counter(r["request_id"] for r in rows)
    old = {r["id"]: r for r in previous}
    check(len(rows) == len(previous) == len(old) and {r["id"] for r in rows} == old.keys(), "ID drift")
    return [r if sizes[r["request_id"]] == 1 else old[r["id"]] for r in rows]


def outcomes(rows):
    by_request = defaultdict(list)
    for p in rows:
        by_request[p["request_id"]].append(p["gold_action"] == p["final_action"])
    return by_request


def upper(arms):
    common, groups, buckets = [], defaultdict(list), defaultdict(Counter)
    hits = 0
    for column in zip(*arms.values(), strict=True):
        row = column[0]
        check(all(all(r[field] == row[field] for field in ("id", "request_id", "gold_action"))
                  for r in column), "Misaligned comparison")
        correct = {name for name, p in zip(arms, column, strict=True) if p["gold_action"] == p["final_action"]}
        if not correct:
            common.append(dict(id=row["id"], request=row["request_id"], gold=row["gold_action"],
                               actions={a: r["final_action"] for a, r in zip(arms, column, strict=True)}))
        hits += bool(correct)
        groups[row["request_id"]].append(correct)
    for items in groups.values():
        buckets[str(len(items))].update(total=1, single=int(bool(set.intersection(*items))), per_item=int(all(items)))
    return dict(correct=hits, common_errors=common, buckets=buckets,
                single=sum(b["single"] for b in buckets.values()), per_item=sum(b["per_item"] for b in buckets.values()))


def evaluate(rows, thresholds):
    metrics = final_action_metrics(rows)
    gates = gate_results(metrics, {k: v for k, v in thresholds.items() if k in metrics})
    buckets = defaultdict(Counter)
    requests = outcomes(rows)
    for group in requests.values():
        buckets[str(len(group))].update(total=1, correct=int(all(group)))
    whole = sum(all(group) for group in requests.values())
    if set(buckets) == {"2", "4", "8"}:
        parts = {"overall": dict(correct=whole, total=len(requests)), **{k+"_tasks": v for k, v in buckets.items()}}
        for k, v in parts.items():
            name = "long_request_exact_completion_"+k
            gates.update(gate_results({name: {"estimate": v["correct"]/v["total"]}}, {name: thresholds[name]}))
    return dict(correct=sum(map(sum, requests.values())), whole=whole, buckets=buckets, gates=gates,
                failed=[k for k, v in gates.items() if not v["passed"]])


def classify(panels, prior, thresholds):
    tables = {k: evaluate(rows, thresholds) for k, rows in panels.items()}
    failed = [k+"/"+name for k in ("short", "long") for name in tables[k]["failed"]]
    for k in ("binding", "coverage", "free", "independent", "direct"):
        grouped = k in ("independent", "direct")
        if tables[k]["whole" if grouped else "correct"] < (prior[k]["whole"] if grouped else prior[k])["correct"]:
            failed.append(k+"/regression")
    return dict(eligible=not failed, failed=failed, panels=tables)


def audit():
    study, log = verify("three-way-reopening", "")
    repeat, run = verify("three-way-reopening", "-repeat")
    records = compare(study, repeat)
    check(study["labels"] == LABELS and records == 12912 and study["checked"] == 1058, "Scope drift")
    previous, previous_log = verify("clause-evidence", "")
    prior = previous["results"]["mean_101"]
    ceiling = read(CEILING)
    check(ceiling["panel_sha256"] == previous_log["result_sha256"], "Unrelated ceiling")
    for name, sha in study["sources"].items():
        check(digest(EVIDENCE / (name+".json")) == sha, "Reference changed")
    short = ROOT / "data-v3/validation.jsonl"
    lengths = {r["id"]: len(r["state"]) for r in map(json.loads, short.read_text().splitlines())}
    thresholds = read(PROTOCOL)["thresholds"]
    check(Counter(study["folds"]) == {i: 32 for i in range(6)}, "Unexpected held-out support")
    arms, details, paired, selection, structural = study["results"], {}, {}, {}, {}
    for arm, panels in arms.items():
        sizes = study["support"][arm]
        expanded = arm.endswith("expanded")
        check(len(sizes) == (7 if expanded else 1) and all(
            v["rows"] == (2814 if slot == "None" else 2782) if expanded else v["rows"] == 2130
            for slot, v in sizes.items()), "Fit size drift")
        details[arm] = {}
        raw, replay = {}, {}
        for k, x in panels.items():
            rows = raw[k] = x["predictions"]
            check([decide(s) for s in x["scores"]] == [r["final_action"] for r in rows], "F10 drift")
            ref = prior[k]
            rec = summarize(ref, x, "vs_prior")
            fixed = set(rec["changes"]["gained"])
            reasons = ceiling["panels"][k]["impossible"]
            rec["rescued"] = {reason: sorted(fixed.intersection(ids)) for reason, ids in reasons.items()}
            if k == "short":
                turns = defaultdict(Counter)
                for row in rows:
                    ident = row["id"]
                    turns[str(lengths[ident])].update(total=1, correct=int(row["gold_action"] == row["final_action"]),
                                                      gain=int(ident in fixed), loss=int(ident in rec["changes"]["lost"]))
                rec["turns"] = turns
            details[arm][k] = rec
            replay[k] = split(rows, ref["predictions"])
        for method, outputs in ((selection, raw), (structural, replay)):
            method[arm] = classify(outputs, prior, thresholds)
            if arm.startswith("history"):
                method[arm]["eligible"] = False
                method[arm]["failed"].append("negative_control")
    for source in ("mixed", "expanded"):
        paired[source] = {k: deltas(arms["full_"+source][k], arms["task_"+source][k]) for k in prior}
    pool = {k: {a: x[k]["predictions"] for a, x in dict(arms, prior=prior).items()
                if not a.startswith("history")} for k in prior}
    return dict(code_sha256=digest(Path(__file__)), original=log["result_sha256"], repeat=run["result_sha256"],
                records=records, protocol=digest(PROTOCOL), ceiling=digest(CEILING), short=digest(short),
                details=details, full_to_task=paired, raw=selection, structural=structural,
                candidates=list(pool["short"]), upper={k: upper(x) for k, x in pool.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    write(args.output, result)
    print(result["records"], {k: [a for a, x in result[k].items() if x["eligible"]] for k in ("raw", "structural")})
