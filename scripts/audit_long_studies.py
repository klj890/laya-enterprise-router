"""Recount long-study predictions, verify run records, compare independent process replays."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_context_record import check, read, recount
from replay_context_studies import ROOT, EVIDENCE, compare, digest, write

STUDIES = ("long-source", "template-transfer", "context-dispatch")


def verify(name, suffix):
    folder = EVIDENCE / f"{name}-2026-12-12{suffix}"
    first, log = [read(folder / f"{key}.json") for key in ("launch", "run")]
    check(all(log[k] == v for k, v in first.items()), "Invocation mismatch")
    check(log["returncode"] == 0 and "error" not in log and log["mps_available"], "Unsuccessful run")
    check(digest(ROOT / "scripts/run_research_record.py") == log["runner_sha256"], "Runner drift")
    target = folder / "results.json"
    check(digest(target) == log["result_sha256"], "Raw result changed")
    report = read(target)
    for k, p in (("code", ROOT / f"scripts/validate_{name.replace('-', '_')}.py"),
                 ("plan", ROOT / f"docs/plans/2026-12-12-{name}.md")):
        check(digest(p) == log[k + "_sha256"] == report[k + "_sha256"], f"{k} mismatch")
    return report, log


def deltas(old, new):
    before = {r["id"]: r for r in old["predictions"]}
    after = {r["id"]: r for r in new["predictions"]}
    check(before.keys() == after.keys(), "Incompatible comparison")
    diff = {"gained": [], "lost": [], "wrong_to_wrong": []}
    hits = defaultdict(lambda: [True, True])
    for identity, row in before.items():
        other = after[identity]
        check(all(row[k] == other[k] for k in ("gold_action", "execution", "request_id")), "Reference mismatch")
        previous, current = row["final_action"], other["final_action"]
        gold = row["gold_action"]
        req = hits[row["request_id"]]
        req[0] &= gold == previous
        req[1] &= gold == current
        if previous != current:
            field = "gained" if current == gold else "lost" if previous == gold else "wrong_to_wrong"
            diff[field].append(identity)
    diff["request_gains"] = [key for key, (a, b) in hits.items() if not a and b]
    diff["request_losses"] = [key for key, (a, b) in hits.items() if a and not b]
    return diff


def audit_history(study):
    records = study["results"]
    outcomes = {}
    for k, routing in study["routing"].items():
        by_id = {r["id"]: r for r in routing}
        source = {a: {p["id"]: p for p in panels[k]["predictions"]} for a, panels in records.items()}
        check(all(m.keys() == by_id.keys() for m in source.values()), "Incomplete route log")
        counts = Counter()
        for identity, r in by_id.items():
            use = r["relevant"] and r["background"] is not None
            check(use == r["used"], "Unexpected gate")
            counts["used"] += use
            actions = {a: m[identity]["final_action"] for a, m in source.items()}
            check(actions["union"] == ("clarify" if actions["lexical"] == "clarify" else actions["ridge"]),
                  "Union mismatch")
            for arm in ("ridge", "union"):
                check(actions[arm + "_history"] == (r["background"] if use else actions[arm]), "Dispatch mismatch")
        check(counts["used"] == study["routing_counts"][k]["used"], "Route count drift")
        outcomes[k] = deltas(records["ridge"][k], records["ridge_history"][k])
    return outcomes


def audit():
    verified, sources, summaries, reports = {}, {}, {}, {}
    for name in STUDIES:
        original, log = verify(name, "")
        replay, run = verify(name, "-repeat")
        verified[name] = compare(original, replay)
        sources[name] = dict(original=log["result_sha256"], repeat=run["result_sha256"])
        reports[name] = original
        summaries[name] = {}
        for arm, panels in original["results"].items():
            summaries[name][arm] = {}
            for key, scores in panels.items():
                counts = recount(scores)
                if "whole" in scores:
                    check(all(sum(x[m] for x in counts["whole_requests"].values()) == scores["whole"][m]
                              for m in ("correct", "total")), "Request count mismatch")
                summaries[name][arm][key] = counts
    s8, s9, s10 = [reports[n] for n in STUDIES]
    check(s8["reference_sha256"] == digest(EVIDENCE / "note-control-2026-12-12.json"), "Study 7 drift")
    check(s9["prior_sha256"] == sources[STUDIES[0]]["original"] and
          s10["prior_sha256"] == sources[STUDIES[1]]["original"], "Broken study chain")
    for panel, record in s10["results"]["ridge"].items():
        check(record["predictions"] == s9["results"]["combined_ridge"][panel]["predictions"], "Baseline drift")
    transitions = audit_history(s10)
    return dict(raw_hashes=sources, verified=verified, prediction_records=sum(verified.values()),
                tables=summaries, evidence_effect=transitions, code_sha256=digest(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit()
    write(args.output, report)
    print(report["verified"], report["prediction_records"])
