"""Recalculate arithmetic and logical references for the frozen joint failures."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from itertools import permutations
import json
import math
from pathlib import Path
import re

from enterprise_router.paired_failure_audit import load_bundle


# The constraint transcriptions refer only to the exact, replay-verified screen.
# Indexes are zero-based; order is left to right, best to worst, oldest to newest,
# or cheapest to most expensive, as appropriate for each question.
ORDERS = {
    82: ("owl|crow|cardinal", "crow<cardinal|cardinal<owl", {}, 0),
    88: ("blue jay|raven|crow|falcon|quail", "crow<quail|quail<blue jay", {"falcon": 0, "raven": 1}, 3),
    91: ("blue jay|cardinal|hawk|hummingbird|quail", "quail<blue jay|blue jay<hummingbird",
         {"cardinal": 2, "quail": 1}, 4),
    93: ("Rob|Ada|Dan|Joe|Mel", "Ada<Mel|Mel<Dan|Dan<Joe", {"Ada": 1}, 4),
    95: ("quail|raven|hummingbird|robin|falcon|owl|blue jay", "blue jay<falcon|raven<robin|hummingbird<quail",
         {"blue jay": 5, "owl": 4, "raven": 2}, 5),
    96: ("sedan|minivan|motorcyle|limousine|hatchback|truck|tractor",
         "motorcyle<tractor|hatchback<limousine|truck<hatchback|tractor<truck", {"minivan": 5, "sedan": 4}, 6),
    97: ("blue book|yellow book|brown book|gray book|green book|purple book|orange book",
         "brown book<blue book|purple book<green book|green book<yellow book|blue book<purple book",
         {"gray book": 6, "brown book": 1}, 5),
    99: ("loquats|watermelons|oranges|kiwis|apples|plums|peaches", "oranges<apples|apples<peaches",
         {"plums": 0, "watermelons": 4, "kiwis": 6, "loquats": 2}, 3),
}
ARITHMETIC = {
    49: 2 * Fraction(35, 1 + 2 + 4),
    54: Fraction(3, 2) * Fraction(8, 2),
    57: (2 + 4 + 5) - (1 + 5) + 1,
    62: 5 * 60 - 20 + 10,
    63: (20 + 2 * 20 + 40 + (20 + 2 * 20)) // 20,
    65: 400 * (1 - Fraction(1, 4)) * (1 - Fraction(2, 5)),
    67: math.ceil(Fraction(60 * 2 + (365 - 60) * 4, 5 * 16)),
    70: 45 + (45 - 18) + 15 + (15 + 5),
    71: 40 + 4 + 2 * 4 * 3 * 50,
    72: 20 - (2 + (4 * 2 - 2) + (4 * 2 - 2) // 2),
    73: 150 + 20 * 100 + 600 * 200 + 24 * 300 - 129_000,
    74: Fraction(2 * 50 + 100 - 150, 2),
    75: 5 * 12 - 2 * 12 - 7 - 2 * 7,
    76: 2 * 5 * (1 - Fraction(1, 5)) + 3 * 5,
    78: 3 * 4 + 6 * 6 + (6 - 3) * 8,
    79: Fraction(37 - 3 * 4 - 2 * 2, 12 - 3 - 2),
}
VISIBLE_SOLUTIONS = {
    (49, "nine"): "Celine: 10",
    (54, "four"): "Time = 6 minutes.",
    (54, "nine"): "Time = 6 minutes.",
}
OPTION_LINE = re.compile(r"(?m)^(\([A-G]\)) ([^\n]+)$")
ASSIGNMENT = re.compile(r"([A-Z][a-z]+) (?:has an? |is playing |gets )([^,\n.]+)")
SWAP = re.compile(r"(?:First|Then|Finally), ([A-Z][a-z]+) and ([A-Z][a-z]+) "
                  r"(?:swap|trade) (?:their )?(?:balls|positions|books|gifts)\.")
TARGET_OWNER = re.compile(r"At the end of the (?:game|match|semester|event), ([A-Z][a-z]+) (?:has|is playing)")


def ordering_subject(index):
    objects, constraints, pinned_positions, target = ORDERS[index]
    pairs = [pair.split("<") for pair in constraints.split("|")]
    subjects = set()
    solution_count = 0
    for order in permutations(objects.split("|")):
        positions = {item: position for position, item in enumerate(order)}
        if (all(positions[item] == position for item, position in pinned_positions.items())
                and all(positions[before] < positions[after] for before, after in pairs)):
            subjects.add(order[target])
            solution_count += 1
    if len(subjects) != 1:
        raise ValueError(f"No unique answer in ordering case {index}")
    return subjects.pop(), solution_count


def tracked_object(prompt):
    setup = prompt.split("\n", 1)[0].rsplit(":", 1)[-1]
    holdings = dict(ASSIGNMENT.findall(setup))
    swaps = SWAP.findall(prompt)
    target = TARGET_OWNER.search(prompt)
    if not target or len(holdings) not in (3, 5, 7) or len(swaps) != len(holdings):
        raise ValueError("Unrecognized frozen object-tracking format")
    for left, right in swaps:
        holdings[left], holdings[right] = holdings[right], holdings[left]
    return holdings[target.group(1)]


def recheck(rows):
    counts = Counter()
    checks = []
    for row in rows:
        index = row["sequence_index"]
        expected = row["verifier"].get("expected")
        record = {"request_id": row["request_id"], "request_sha256": row["request_sha256"],
                  "source": row["source_id"], "sequence_index": index}
        if row["source_id"] == "gsm8k":
            if ARITHMETIC[index] != Fraction(str(expected)):
                raise ValueError(f"Arithmetic answer differs from the frozen reference for {index}")
            record.update(method="arithmetic_transcribed_from_request", recalculated=str(ARITHMETIC[index]))
            for model in ("four", "nine"):
                if row[model]["failure_type"] != "truncation":
                    raise ValueError(f"Arithmetic completion status drift for {index}")
                quote = VISIBLE_SOLUTIONS.get((index, model))
                if quote and quote not in row[model]["response"]:
                    raise ValueError(f"Answer evidence drift for {model} at {index}")
                record[model] = "answer_visible_before_cap" if quote else "truncated"
                counts[record[model]] += 1
        elif row["source_id"] == "bbh":
            prompt = row["request_state"][-1]["content"]
            options = dict(OPTION_LINE.findall(prompt))
            if index in ORDERS:
                subject, order_count = ordering_subject(index)
                matches = [label for label, text in options.items()
                           if text.startswith((f"{subject} ", f"The {subject} "))]
                record.update(method="ordering_constraints", consistent_orders=order_count)
            else:
                item = tracked_object(prompt)
                matches = [label for label, text in options.items() if text == item]
                record["method"] = "simulate_object_swaps"
            if matches != [expected]:
                raise ValueError(f"Logical answer differs from the frozen reference for {index}")
            record["recalculated"] = matches[0]
            for model in ("four", "nine"):
                output = row[model]["response"].strip()
                if row[model]["failure_type"] == "truncation":
                    record[model] = "truncated"
                elif output in options and output != matches[0]:
                    record[model] = "completed_wrong_option"
                else:
                    raise ValueError(f"Unexpected logical outcome for {model} at {index}")
                counts[record[model]] += 1
        else:
            record["method"] = "refer_to_ifeval_constraint_trace_and_human_review"
        checks.append(record)
    if len(checks) != 39 or counts != {"answer_visible_before_cap": 3, "truncated": 30, "completed_wrong_option": 37}:
        raise ValueError("Joint-failure reference coverage drift")
    return checks, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = Path("reports/evidence")
    summary, rows = load_bundle(evidence / "paired-failure-audit-v1",
                                Path("data/candidate-router-v1/public-screen-v1"),
                                evidence / "public-screen-v4b-batch8-4b-quality-v1",
                                evidence / "paired-screen-next-v1/run",
                                evidence / "public-screen-v5b-batch8-9b-feasibility-v1")
    checks, counts = recheck(rows)
    report = {"scope": "AI-assisted independent calculation on existing development failures",
              "source_review_sha256": summary["review_jsonl_sha256"], "human_reviewed": 0,
              "historical_scores_unchanged": True, "execution_authorized": False,
              "reference_counts": Counter(check["method"] for check in checks),
              "outcome_counts": counts, "checks": checks}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
