"""Surface-only training diagnostics. Never read validation or withheld rows."""
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import unicodedata

from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import LABELS, read_rows
from audit_long_generator_shortcuts import fit_periodic, fit_transitions
from short_evidence_panel import panel
from validate_rag_development_calibration import FOLDS, assign

ROOT = Path(__file__).resolve().parents[1]


def signal(row, kind):
    roles = tuple(t["role"] for t in row["state"])
    text = row["state"][-1]["content"].rstrip()
    punctuation = "".join(x for x in text if unicodedata.category(x).startswith("P"))
    last = text[-1] if text and unicodedata.category(text[-1]).startswith("P") else ""
    return {"majority": (), "roles": roles, "final_punctuation": last, "punctuation": punctuation,
            "joint": (roles, last, punctuation)}[kind]


def held_out_counts(rows, folds, kind):
    correct, unseen, size = [], [], []
    for fold in range(FOLDS):
        counts, prior = defaultdict(Counter), Counter()
        for r, slot in zip(rows, folds, strict=True):
            if slot != fold:
                counts[signal(r, kind)][r["label"]] += 1
                prior[r["label"]] += 1
        if not prior or fold not in folds:
            raise ValueError("Empty partition in grouped train-only diagnostic")
        hits = missing = n = 0
        for r, slot in zip(rows, folds, strict=True):
            if slot == fold:
                key = signal(r, kind)
                missing += key not in counts
                hits += max(LABELS, key=counts.get(key, prior).__getitem__) == r["label"]
                n += 1
        correct.append(hits)
        unseen.append(missing)
        size.append(n)
    return dict(correct=sum(correct), total=sum(size), unseen=sum(unseen), correct_per_fold=correct, sizes=size)


def inspect_train(rows):
    owners = {}
    contexts = defaultdict(lambda: defaultdict(set))
    executions = defaultdict(Counter)
    for row in rows:
        if row["split"] != "train" or row["label"] not in LABELS or row["state"][-1]["role"] != "user":
            raise ValueError("Expected a train request ending in user text")
        family = row["scenario_family_id"]
        for field in ("request_id", "conversation_id", "group_id", "state"):
            value = normalized_state(row[field]) if field == "state" else row[field]
            if not value or owners.setdefault((field, value), family) != family:
                raise ValueError(f"Cross-family or missing identity: {field}")
        context = normalized_state(row["state"][:-1])
        last = normalized_state(row["state"][-1:])
        labels = contexts[family, last][context]
        labels.add(row["label"])
        if len(labels) > 1:
            raise ValueError("Conflicting labels for identical conversation")
        executions[row["expected_execution"]]["/".join(t["role"] for t in row["state"])] += 1
    switch, preserve = set(), set()
    for (family, _), by_history in contexts.items():
        labels = Counter(next(iter(actions)) for actions in by_history.values())
        if len(labels) > 1:
            switch.add(family)
        if max(labels.values()) > 1:
            preserve.add(family)
    folds = assign(rows)
    probes = {k: held_out_counts(rows, folds, k) for k in
              ("majority", "roles", "final_punctuation", "punctuation", "joint")}
    for value in probes.values():
        value["net_over_majority"] = value["correct"] - probes["majority"]["correct"]
    return dict(rows=len(rows), families=len(set(k[0] for k in contexts)), switch_families=len(switch),
                stable_families=len(preserve), execution_layouts=executions, probes=probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output path")
    short, long = (ROOT / name / "train.jsonl" for name in ("data-v3", "data-v3-long"))
    requests = [json.loads(line) for line in long.read_text().splitlines()]
    if any(r["split"] != "train" for r in requests):
        raise ValueError("Expected long train only")
    try:
        period, _ = fit_periodic(requests)
    except ValueError:
        period = None
    try:
        transitions = len(fit_transitions(requests))
    except ValueError:
        transitions = None
    result = {
        "scope": "train-only family folds; diagnostic, no release or fit decision",
        "sha256": {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in (
            short, long, Path(__file__).resolve(), ROOT / "scripts/short_evidence_panel.py",
            ROOT / "docs/plans/2026-12-12-training-audit.md", ROOT / "scripts/audit_long_generator_shortcuts.py",
            ROOT / "scripts/validate_rag_development_calibration.py")},
        "short": inspect_train(read_rows(short, "train")), "binding": inspect_train(panel("train")),
        "long": {"requests": len(requests), "period": period, "deterministic_transitions": transitions,
                 "execution": Counter(t["expected_execution"] for r in requests for t in r["subtasks"])},
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
