"""R18. Oracle coverage and exact minimum repairs for 80% completion in every bucket."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_context_record import check, read, recount
from audit_long_studies import verify, deltas
from audit_three_way_reopening import PROTOCOL, LABELS, outcomes, upper
from replay_context_studies import ROOT, digest, compare, write

STUDIES = ("long-source", "template-transfer", "context-dispatch", "evidence-gate", "missing-arguments",
           "clarification-contrasts", "template-attribution", "class-balance", "clause-evidence", "three-way-reopening")
PLAN = ROOT / "docs/plans/2026-12-12-historical-budget.md"


def min_repairs(rows):
    requests = outcomes(rows)
    errors = defaultdict(list)
    for key, group in requests.items():
        errors[len(group)].append((group.count(False), key))
    buckets = {}
    for size, pairs in sorted(errors.items()):
        target = (4*len(pairs)+4)//5
        cheapest = [(n, r) for n, r in sorted(pairs)[:target] if n]
        buckets[str(size)] = dict(total=len(pairs), target=target, correct=sum(n == 0 for n, r in pairs),
                                  requests=len(cheapest), items=sum(n for n, r in cheapest),
                                  witness=[r for n, r in cheapest])
    counts = Counter(p["gold_action"] for p in rows)
    hits = Counter(p["gold_action"] for p in rows if p["gold_action"] == p["final_action"])
    deficits = {k: max(0, counts[k]-counts[k]//(20 if k == "retrieve" else 10)-hits[k]) for k in LABELS}
    required = sum(b["requests"] for b in buckets.values())
    items = sum(b["items"] for b in buckets.values())
    br, bi = len(requests)//10, len(rows)//10
    return dict(buckets=buckets, whole=sum(b["correct"] for b in buckets.values()), correct=sum(hits.values()),
                budget_requests=br, budget_items=bi, need_requests=required, need_items=items,
                deficits=deficits, class_min=sum(deficits.values()), joint_lower=max(items, sum(deficits.values())),
                excluded=required > br or max(items, sum(deficits.values())) > bi)


def audit():
    protocol = read(PROTOCOL)["thresholds"]
    check([protocol[k]["minimum"] for k in ("retrieve_recall","skip_correct","clarify_recall")] == [.95,.9,.9]
          and all(protocol["long_request_exact_completion_"+k]["minimum"] == .8
                  for k in ("overall","2_tasks","4_tasks","8_tasks"))
          and all(protocol["fallback_rate_"+k]["maximum"] == .1 for k in ("short","long_request","long_subtask")),
          "Protocol drift")
    sources, pools = {}, defaultdict(dict)
    latest, _ = verify(STUDIES[-1], "")
    ref = latest["results"]["full_mixed"]
    for n, name in enumerate(STUDIES, 8):
        data, log = verify(name, "")
        again, run = verify(name, "-repeat")
        check(compare(data, again) > 0, "Missing repeat")
        sources[name] = dict(original=log["result_sha256"], repeat=run["result_sha256"])
        arms = data["results"]
        if n in (11, 12):
            check(data["prior_sha256"] == sources[STUDIES[n-9]]["original"], "Broken panel provenance")
            for k in ref:
                if k != "coverage":
                    previous = pools[k]["10/ridge" if n == 11 else "11/both"]
                    check(arms["body" if n == 11 else "base"][k]["predictions"] == previous, "Replay drift")
            if n == 12:
                check(arms["base"]["coverage"]["predictions"] == pools["coverage"]["10/ridge"], "Coverage drift")
        for arm, panels in arms.items():
            if n == 17 and arm.startswith("history_"):
                continue
            expected = set(ref) - ({8: {"coverage","direct"}, 11: {"coverage"}}.get(n, set()))
            check(expected == set(panels).intersection(ref), "Panel drift")
            for k in ref:
                if k not in panels:
                    continue
                if n not in (11, 12):
                    check(data.get("rows_sha256", data.get("inputs"))[k] == latest["inputs"][k], "Data drift")
                x = panels[k]
                recount(x)
                deltas(ref[k], x)
                pools[k][f"{n}/{arm}"] = x["predictions"]
    tables = {}
    for k, candidates in pools.items():
        same = defaultdict(list)
        for key, rows in candidates.items():
            same[tuple(p["final_action"] for p in rows)].append(key)
        classes = list(same.values())
        reduced = {g[0]: candidates[g[0]] for g in classes}
        bound = upper(reduced)
        results = {arm: min_repairs(rows) for arm, rows in reduced.items()}
        tables[k] = dict(arms=len(candidates), unique=len(classes), duplicates=classes, upper=bound, results=results)
    return dict(plan=digest(PLAN), code=digest(Path(__file__)), protocol=digest(PROTOCOL), sources=sources,
                panels=tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit()
    write(args.output, report)
    for k, row in report["panels"].items():
        print(k, row["arms"], row["unique"], *(row["upper"][j] for j in ("correct","single","per_item")),
              min(s["need_requests"] for s in row["results"].values()),
              sum(not s["excluded"] for s in row["results"].values()))

