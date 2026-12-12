"""Recount the archived context results without models and export a paired case ledger."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from enterprise_router.runtime import LABELS
from replay_context_studies import EVIDENCE, ROOT, STUDIES, compare, digest, write
from short_evidence_panel import panel


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def recount(score):
    predictions = score["predictions"]
    matrix = {g: {a: 0 for a in LABELS} for g in LABELS}
    by_execution = defaultdict(Counter)
    requests = defaultdict(list)
    for p in predictions:
        g, a = p["gold_action"], p["final_action"]
        matrix[g][a] += 1
        kind = by_execution[p["execution"]]
        kind["correct"] += g == a
        kind["total"] += 1
        requests[p["request_id"]].append(g == a)
    check(len(predictions) == len({p["id"] for p in predictions}) == score["total"], "Prediction ID drift")
    check(dict(by_execution) == score["by_execution"], "Execution breakdown drift")
    correct = sum(matrix[a][a] for a in LABELS)
    check(correct == score["correct"], "Action count drift")
    whole = {}
    if "request_completion" in score:
        for group in requests.values():
            part = whole.setdefault(str(len(group)), Counter())
            part["total"] += 1
            part["correct"] += all(group)
        check(set(whole) == set(score["request_completion"]), "Bucket drift")
        for n, part in whole.items():
            check(all(score["request_completion"][n][k] == v for k, v in part.items()), "Completion drift")
    return dict(correct=correct, total=len(predictions), matrix_gold_by_prediction=matrix,
                by_execution=by_execution, whole_requests=whole)


def ledger(rows, results, key):
    # Deliberately reconstruct by the fixture's identifiers, independent of text matching in the fit script.
    by_id = {r["id"]: r for r in rows}
    index = {}
    for arm, panels in results.items():
        actions = panels[key]["predictions"]
        check({p["id"] for p in actions} == set(by_id), "Ledger scope drift")
        check(all(by_id[p["id"]]["label"] == p["gold_action"] for p in actions), "Reference drift")
        index[arm] = {p["id"]: p["final_action"] for p in actions}
    cases = []
    for row in rows:
        if row["distractor"]:
            continue
        prefix, flag, owner, target = row["id"].rsplit("-", 3)
        check(prefix == row["scenario_family_id"] and flag == "0", "Unexpected fixture ID")
        other = by_id[f"{prefix}-1-{owner}-{target}"]
        check(other["distractor"] and other["state"][1:] == row["state"][1:] and
              other["label"] == row["label"], "Not a controlled pair")
        cases.append(dict(family=prefix, owner=owner, target=target, gold=row["label"],
                          ids=[row["id"], other["id"]], original=row["state"],
                          with_note=other["state"][0]["content"],
                          predictions={arm: [a[row["id"]], a[other["id"]]] for arm, a in index.items()}))
    for arm, panels in results.items():
        groups = defaultdict(list)
        measures = Counter()
        for r in cases:
            a, b = r["predictions"][arm]
            g = r["gold"]
            measures["total"] += 1
            measures["lost"] += a == g != b
            measures["gained"] += a != g == b
            measures["changed"] += a != b
            measures["both_correct"] += a == b == g
            groups[r["family"], r["target"]].append(r)
        expected = panels[key]["diagnostics"]
        check(dict(measures) == expected["note"], "Note intervention mismatch")
        full = Counter()
        counts = defaultdict(Counter)
        for (_, target), group in groups.items():
            check(len(group) == 2 and len({r["owner"] for r in group}) == 2, "Missing owner")
            kind = "stable" if target == "unknown" else "switch"
            if kind == "switch":
                full["total"] += 1
                full["correct"] += all(r["predictions"][arm] == [r["gold"]] * 2 for r in group)
            for i, condition in enumerate(("absent", "present")):
                part = counts[f"{condition}_{kind}"]
                part["total"] += 1
                part["both_correct"] += all(r["predictions"][arm][i] == r["gold"] for r in group)
                part["changed"] += len({r["predictions"][arm][i] for r in group}) == 2
        check(dict(full) == expected["four"] and all(dict(c) == expected[k] for k, c in counts.items()),
              "Ownership contrast mismatch")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = read(args.replay / "summary.json")
    check(digest(args.replay / "environment.json") == summary["environment_sha256"], "Environment drift")
    tables, verified, sources = {}, {}, {}
    for name, script in STUDIES.items():
        source = EVIDENCE / f"{name}-2026-12-12.json"
        run = args.replay / f"{name}-run.json"
        result = args.replay / f"{name}.json"
        record = read(run)
        check(digest(run) == summary["records"][name] and record["returncode"] == 0, "Invalid run")
        check(digest(result) == record["replay_sha256"] and digest(source) == record["original_sha256"], "Evidence drift")
        check(digest(ROOT / f"scripts/{script}.py") == record["code_sha256"] and
              digest(ROOT / f"docs/plans/2026-12-12-{name}.md") == record["plan_sha256"], "Study changed")
        report = read(source)
        sources[name] = digest(source)
        verified[name] = compare(report, read(result))
        if name != "context-coverage":
            tables[name] = {arm: {key: recount(score) for key, score in panels.items()}
                            for arm, panels in report["results"].items()}
    check(verified == summary["checked_predictions"] and sum(verified.values()) == summary["total"], "Count drift")
    results = read(EVIDENCE / "note-control-2026-12-12.json")["results"]
    cases = {key: ledger(panel(split), results, key)
             for split, key in (("train", "binding_oof"), ("validation", "binding"))}
    write(args.output, dict(verified_predictions=verified, sources=sources, tables=tables, cases=cases,
                            note_order=["absent", "present"], script_sha256=digest(Path(__file__))))
    print("Verified", sum(verified.values()), "prediction records and", sum(map(len, cases.values())), "note pairs")


if __name__ == "__main__":
    main()
