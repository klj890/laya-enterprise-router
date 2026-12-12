"""Exploratory F29 ceilings. Gold is used only after inference, never for routing."""
import argparse
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

from compare_consumer_decisions import load, verified
from audit_consumer_decisions import decision
from consumer_panel import SIZES
from replay_context_studies import write
from run_consumer_decisions import LABELS, require


def focus(meta, predictions):
    groups = defaultdict(list)
    confusion = {k: Counter() for k in LABELS}
    for m, pred in zip(meta, predictions, strict=True):
        if m["panel"] == "independent" and m["is_focus"]:
            gold, action = m["gold"], decision(pred)
            confusion[gold][action] += 1
            groups[m["family"]].append((gold, action))
    require(len(groups) == 24 and all(len(v) == 3 and {g for g, _ in v} == set(LABELS)
                                     for v in groups.values()), "Unmatched focus triplet")
    hits = [sum(g == a for g, a in v) for v in groups.values()]
    return dict(correct=sum(hits), triplets_correct=hits.count(3), confusion=confusion,
                always_retrieve=sum(all(a == "retrieve" for _, a in v) for v in groups.values()))


def upper_bound(groups):
    # Within a group, each row is a subtask and each column is a fixed candidate.
    one = sum(any(all(column) for column in zip(*rows, strict=True)) for rows in groups)
    mixed = sum(all(any(row) for row in rows) for rows in groups)
    return dict(total=len(groups), single_model=one, per_item=mixed)


def analyse(meta, runs):
    result = {}
    for panel in SIZES:
        requests = defaultdict(list)
        unsolved = []
        for m, *preds in zip(meta, *runs, strict=True):
            if m["panel"] != panel:
                continue
            hits = tuple(decision(p) == m["gold"] for p in preds)
            requests[m["request"]].append(hits)
            if not any(hits):
                unsolved.append(m["id"])
        report = dict(uncovered_ids=unsolved, uncovered=len(unsolved), total=SIZES[panel])
        if panel in ("long", "independent", "direct"):
            report["requests"] = upper_bound(list(requests.values()))
            bins = {}
            for k in (2, 4, 8):
                groups = [r for r in requests.values() if len(r) == k]
                bins[str(k)] = dict(upper_bound(groups), target=ceil(.8*len(groups)))
            report["bins"] = bins
        result[panel] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = ["laya-l4", "kev-l4", "flash-l4"]
    meta = load(args.root/"local-labels.json")
    runs = {n: verified(args.root, n) for n in names}
    result = analyse(meta, list(runs.values()))
    write(args.output, dict(models=names, panels=result, focus={n: focus(meta, r) for n, r in runs.items()}))
