"""Bind archived long-routing actions and measure reference-only repair bounds."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path

from audit_long_fallback_capacity import MINIMUM_COMPLETION
from audit_research_comparisons import group_interval
from audit_routing_development_gates import bind, bind_subtasks, read, reference_rows
from enterprise_router.runtime import LABELS


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/evidence"
VALIDATION = ROOT / "data-v3-long/validation.jsonl"
SOURCES = {
    "e3": EVIDENCE / "e3-mps-rebuild-2026-11-29/long-validation-comparison.json",
    "mixed": EVIDENCE / "long-mixed-training-2026-11-29/long-validation.json",
    "coverage": EVIDENCE / "long-coverage-training-2026-11-29/long-validation.json",
    "long_only": EVIDENCE / "long-only-training-2026-11-29/long-validation.json",
}
BUCKETS = ("all", "2", "4", "8")


def bind_batch(archive, reference):
    if (archive["data_split"] != "validation" or archive["policy"] != "raw" or archive["smoke"]
            or archive["rows"] != len(reference)):
        raise ValueError("Expected full raw archived validation results")
    batch = archive["runs"]["8"]
    if batch["extra_tasks"] or batch["structural_misses"] or set(batch["complete_requests"]) != set(BUCKETS):
        raise ValueError("Action comparison requires matching structure")
    hits = []
    for gold, observed in bind(reference, batch["requests"], "Long validation requests"):
        if (observed["task_count"] != gold["gold_subtask_count"] or observed["extra_tasks"] != 0
                or observed["fallback_used"] is not False or observed["unfinished"] is not False
                or observed["scenario_family_id"] != gold["scenario_family_id"]
                or observed["token_bucket"] != gold["target_token_bucket"]):
            raise ValueError(f"Archived request is not a matched raw action replay: {gold['id']}")
        tasks = list(bind_subtasks(gold["subtasks"], observed["tasks"]))
        if len(tasks) != observed["task_count"] or any(not item["structure_matched"] for item in tasks):
            raise ValueError(f"Archived task coverage differs: {gold['id']}")
        matched = [item["final_action"] == item["gold_action"] for item in tasks]
        if observed["complete"] is not all(matched):
            raise ValueError(f"Archived request completion differs: {gold['id']}")
        hits.append(matched)
    totals = completions(reference, [all(row) for row in hits])
    for bucket, row in batch["complete_requests"].items():
        if totals[bucket] != {"correct": row["correct"], "total": row["total"]}:
            raise ValueError(f"Archived bucket totals differ: {bucket}")
    return hits


def completions(reference, complete):
    grouped = {bucket: {"correct": 0, "total": 0} for bucket in BUCKETS}
    for row, correct in zip(reference, complete, strict=True):
        buckets = ("all", str(row["gold_subtask_count"]))
        for bucket in buckets:
            grouped[bucket]["correct"] += correct
            grouped[bucket]["total"] += 1
    return grouped


def subtask_counts(labels, hits):
    totals = {action: {"correct": 0, "total": 0} for action in LABELS}
    for gold, row in zip(labels, hits, strict=True):
        for label, correct in zip(gold, row, strict=True):
            totals[label]["correct"] += correct
            totals[label]["total"] += 1
    return totals


def describe_model(reference, labels, hits):
    errors = [{label for label, correct in zip(gold, row, strict=True) if not correct}
              for gold, row in zip(labels, hits, strict=True)]
    signatures = Counter("+".join(label for label in LABELS if label in failed) or "none" for failed in errors)
    return {"completion": completions(reference, [not failed for failed in errors]),
            "subtasks": subtask_counts(labels, hits), "request_error_classes": signatures,
            "oracle_replace_one_gold_class": {
                label: completions(reference, [failed <= {label} for failed in errors]) for label in LABELS
            }}


def target_shortfall(completion):
    shortfalls = {bucket: max(0, ceil(MINIMUM_COMPLETION * row["total"]) - row["correct"])
                  for bucket, row in completion.items()}
    return {"research_target": float(MINIMUM_COMPLETION), "additional_completions_by_bucket": shortfalls,
            "minimum_additional_completions_for_all_buckets_and_overall":
                max(shortfalls["all"], sum(shortfalls[bucket] for bucket in BUCKETS[1:]))}


def compare(reference, arms):
    labels = [[task["gold_action"] for task in row["subtasks"]] for row in reference]
    runs = {name: describe_model(reference, labels, hits) for name, hits in arms.items()}
    outcomes_by_request = list(zip(*arms.values(), strict=True))
    request_oracle = [any(all(choices) for choices in models) for models in outcomes_by_request]
    task_oracle = [[any(matches) for matches in zip(*models, strict=True)] for models in outcomes_by_request]
    task_oracle_complete = [all(row) for row in task_oracle]
    if any(request and not task for request, task in zip(request_oracle, task_oracle_complete, strict=True)):
        raise ValueError("Subtask selection cannot be worse than request selection")
    families = [row["scenario_family_id"] for row in reference]
    request_completion = completions(reference, request_oracle)
    task_summary = describe_model(reference, labels, task_oracle)
    return {"comparison": runs,
            "oracle_one_candidate_per_request": {"completion": request_completion,
                                                 "target_shortfall": target_shortfall(request_completion),
                                                 "overall_interval": group_interval(families, request_oracle)},
            "oracle_choose_candidate_per_subtask": {
                "completion": task_summary["completion"], "subtasks": task_summary["subtasks"],
                "target_shortfall": target_shortfall(task_summary["completion"]),
                "remaining_request_error_classes": task_summary["request_error_classes"],
                "overall_interval": group_interval(families, task_oracle_complete),
            },
            "complete_only_by_combining_candidates_in_a_request": completions(
                reference, [subtask and not request for request, subtask in
                            zip(request_oracle, task_oracle_complete, strict=True)],
            )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    source_records = {name: read(path) for name, path in SOURCES.items()}
    hashes = {record["data_sha256"] for record, _ in source_records.values()}
    if len(hashes) != 1:
        raise ValueError("Archived outcomes used different inputs")
    validation_hash = hashes.pop()
    reference = reference_rows(VALIDATION, validation_hash)
    arms = {name: bind_batch(record, reference) for name, (record, _) in source_records.items()}
    result = {"scope": "reference-only action repair bounds on synthetic long validation; no new inference",
              "compute_device": "cpu", "validation_sha256": validation_hash, "batch_size": 8,
              "inputs": {name: {"path": SOURCES[name].relative_to(ROOT).as_posix(), "sha256": sha,
                                "device": record["device"], "precision": record["precision"]}
                         for name, (record, sha) in source_records.items()},
              **compare(reference, arms)}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
