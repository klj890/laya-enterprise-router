"""Bound how many fixed raw long-routing errors an ideal fallback could repair."""

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from enterprise_router.policy_v3 import POLICY_THRESHOLDS


MINIMUM_COMPLETION = Fraction(4, 5)
MAXIMUM_FALLBACK = Fraction(str(POLICY_THRESHOLDS["fallback_rate"]["maximum"]))


def bound(requests):
    if not requests:
        raise ValueError("Expected nonempty long validation")
    buckets = defaultdict(list)
    for row in requests:
        if row["fallback_used"] or row["task_count"] not in (2, 4, 8) or type(row["complete"]) is not bool:
            raise ValueError("Expected fixed raw decisions on supported long validation buckets")
        buckets[row["task_count"]].append(row["complete"])
    total = len(requests)
    correct = sum(row["complete"] for row in requests)
    cap = math.floor(MAXIMUM_FALLBACK * total)
    needed = math.ceil(MINIMUM_COMPLETION * total)
    details = {}
    for tasks, outcomes in sorted(buckets.items()):
        required = math.ceil(MINIMUM_COMPLETION * len(outcomes))
        details[str(tasks)] = {"complete": sum(outcomes), "requests": len(outcomes), "required": required,
                               "repairs_needed": max(0, required - sum(outcomes))}
    minimum_repairs = max(needed - correct, sum(bucket["repairs_needed"] for bucket in details.values()))
    return {"raw_complete": correct, "requests": total, "max_fallback_requests": cap,
            "max_complete_with_ideal_fallback": min(total, correct + cap), "required_complete": needed,
            "min_fallback_requests_for_all_completion_gates": minimum_repairs,
            "min_fallback_rate_for_all_completion_gates": minimum_repairs / total,
            "all_completion_gates_possible": minimum_repairs <= cap, "buckets": details}


def read(path):
    raw = path.read_bytes()
    evidence = json.loads(raw)
    run = evidence["runs"]["8"]
    requests = run["requests"]
    tally = run["complete_requests"]["all"]
    if (evidence["policy"] != "raw" or evidence["data_split"] != "validation" or evidence["smoke"]
            or len(requests) != evidence["rows"] or len({row["id"] for row in requests}) != len(requests)
            or len(requests) != tally["total"] or sum(row["complete"] for row in requests) != tally["correct"]):
        raise ValueError(f"Inconsistent fixed validation evidence: {path}")
    return evidence["data_sha256"], {**bound(requests), "source_sha256": hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs=2, metavar=("NAME", "EVIDENCE"), action="append", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    name_to_path = dict(args.input)
    if len(name_to_path) != len(args.input):
        parser.error("Input names must be unique")
    datasets, comparisons = set(), {}
    for name, filename in name_to_path.items():
        dataset, comparisons[name] = read(Path(filename))
        datasets.add(dataset)
    if len(datasets) != 1:
        raise ValueError("Compared runs must share the same validation input")
    report = {"scope": "fixed raw decisions; an ideal fallback completely repairs any selected request",
              "completion_minimum": float(MINIMUM_COMPLETION), "request_fallback_maximum": float(MAXIMUM_FALLBACK),
              "validation_sha256": datasets.pop(), "results": comparisons}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
