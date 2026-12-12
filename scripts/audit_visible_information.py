"""F51–52: exact action ceilings before tokenization and the residual gap. No fitting."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from audit_context_record import check, read
from audit_long_studies import verify
from enterprise_router.protocol import wilson_interval
from replay_context_studies import ROOT, EVIDENCE, digest, write

PLAN = ROOT / "docs/plans/2026-12-12-visible-information.md"
AUDIT = EVIDENCE / "three-way-reopening-audit-2026-12-12.json"


def fingerprints(study):
    from laya.common import serialize_state
    from validate_three_way_reopening import messages, prepare, panel_hash
    data = prepare()[0]
    check({k: panel_hash(v) for k, v in data.items()} == study["inputs"], "Input hash mismatch")
    panels = {}
    for k in study["results"]["full_mixed"]:
        panels[k] = [
            dict(id=r["id"], family=r.get("scenario_family_id") or r["group_id"], gold=r["label"],
                 **{v: sha256(serialize_state(messages(r, v)).encode()).hexdigest()
                    for v in ("full", "task", "history")})
            for r in data[k]]
    return panels


def bounds(keys, gold, actions):
    groups = defaultdict(list)
    for key, y, a in zip(keys, gold, actions, strict=True):
        groups[key].append((y, a))
    best = conflicts = inconsistent = repeated = 0
    for rows in groups.values():
        counts = Counter(y for y, _ in rows)
        best += max(counts.values())
        conflicts += len(counts) > 1
        inconsistent += len({a for _, a in rows}) > 1
        repeated += len(rows) > 1
    hits = sum(y == a for y, a in zip(gold, actions, strict=True))
    return dict(groups=len(groups), repeated=repeated, conflicts=conflicts, inconsistent=inconsistent,
                total=len(gold), correct=hits, upper=best, unavoidable=len(gold)-best,
                residual=None if inconsistent else best-hits)


def audit(source=None):
    study, log = verify("three-way-reopening", "")
    comparisons = read(AUDIT)
    check(comparisons["original"] == log["result_sha256"], "Different archived experiment")
    panels = read(source)["keys"] if source else fingerprints(study)
    tables, misses, intervals = {}, {}, {}
    for k, rows in panels.items():
        gold = [r["gold"] for r in rows]
        failed = {p["id"] for p in comparisons["upper"][k]["common_errors"]}
        shared = [r for r in rows if r["id"] in failed]
        check(len(failed) == len(shared), "Common failure drift")
        misses[k] = dict(rows=len(shared), unique_tasks=len({r["task"] for r in shared}),
                         families=len({r["family"] for r in shared}), gold=Counter(r["gold"] for r in shared))
        tables[k] = {}
        for arm, records in study["results"].items():
            view, training = arm.split("_")
            folds = study["folds"] if k == "coverage" and training == "expanded" else [None]*len(rows)
            keys = [(f, (r["full"], r["task"]) if view == "dual" else r[view])
                    for f, r in zip(folds, rows, strict=True)]
            x = records[k]
            check([(r["id"], r["gold"]) for r in rows] ==
                  [(p["id"], p["gold_action"]) for p in x["predictions"]], "Reference order drift")
            tables[k][arm] = bounds(keys, gold, [p["final_action"] for p in x["predictions"]])
            if k == "short":
                intervals[arm] = {j: wilson_interval(v["numerator"], v["denominator"])
                                  for j, v in dict(x["actions"], overall=dict(numerator=x["correct"],
                                                                             denominator=x["total"])).items()}
    return dict(plan=digest(PLAN), script=digest(Path(__file__)), comparisons=digest(AUDIT),
                keys=panels, tables=tables, common=misses, short_wilson=intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-record", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.from_record)
    write(args.output, report)
    for name, panel in report["tables"].items():
        print(name, report["common"][name], [(x["upper"], x["conflicts"], x["inconsistent"]) for x in panel.values()])
