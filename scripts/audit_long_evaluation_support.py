"""Count family support in long development validation and quantify the planned blind design."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_routing_development_gates import read, reference_rows


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data-v3-long"
PROTOCOL = ROOT / "reports/evaluation-protocol-v3.json"
PLAN = ROOT / "docs/plans/2026-09-28-rag-routing-precision.md"


def support(rows, minimum):
    request_count = len(rows)
    families = len({row["scenario_family_id"] for row, _ in rows})
    return {"requests": request_count, "families": families, "reference_subtasks": sum(count for _, count in rows),
            "family_support": ("meets_minimum" if families >= minimum else
                               "diagnostic_only" if families else "no_support")}


def development_support(rows, protocol):
    envelope = protocol["support_envelope"]
    sizes = envelope["task_count_buckets"]
    lengths = envelope["whole_request_token_buckets"]
    labels = protocol["labels"]
    minimum = protocol["statistics"]["long"]["minimum_families"]
    counts = {"size": {str(size): [] for size in sizes}, "length": {str(cap): [] for cap in lengths},
              "size_by_length": {f"{size}x{cap}": [] for size in sizes for cap in lengths},
              "gold_action": {label: [] for label in labels},
              "gold_action_by_size": {f"{label}x{size}": [] for label in labels for size in sizes},
              "execution": {kind: [] for kind in ("direct", "live_tool", "retrieve", "clarify")},
              "request_structure": {kind: [] for kind in ("has_dependencies", "retrieve_and_live_tool", "no_retrieval")}}
    exact_families = defaultdict(set)
    for row in rows:
        size, cap = row["gold_subtask_count"], row["target_token_bucket"]
        if (len(row["subtasks"]) != size or size not in sizes or cap not in lengths
                or not 0 < row["actual_input_tokens"] <= cap or not row["scenario_family_id"]):
            raise ValueError(f"Invalid declared request envelope: {row['id']}")
        for field in ("group_id", "conversation_id"):
            exact_families[(field, row[field])].add(row["scenario_family_id"])
        subtasks = row["subtasks"]
        action_counts = Counter(task["gold_action"] for task in subtasks)
        execution_counts = Counter(task["expected_execution"] for task in subtasks)
        counts["size"][str(size)].append((row, size))
        counts["length"][str(cap)].append((row, size))
        counts["size_by_length"][f"{size}x{cap}"].append((row, size))
        for action, count in action_counts.items():
            counts["gold_action"][action].append((row, count))
            counts["gold_action_by_size"][f"{action}x{size}"].append((row, count))
        for execution, count in execution_counts.items():
            counts["execution"].setdefault(execution, []).append((row, count))
        if any(task["dependencies"] for task in subtasks):
            counts["request_structure"]["has_dependencies"].append((row, size))
        if "retrieve" in action_counts and "live_tool" in execution_counts:
            counts["request_structure"]["retrieve_and_live_tool"].append((row, size))
        if "retrieve" not in action_counts:
            counts["request_structure"]["no_retrieval"].append((row, size))
    if any(len(families) != 1 for families in exact_families.values()):
        raise ValueError("A request group or conversation spans multiple scenario-family IDs")
    return {"overall": support([(row, len(row["subtasks"])) for row in rows], minimum),
            **{dimension: {key: support(items, minimum) for key, items in slices.items()}
               for dimension, slices in counts.items()}}


def design_support(plan, protocol, dataset_manifest):
    recommendation = re.search(r"长测试按2/4/8个gold子任务各(\d+)条覆盖", plan)
    calibration = re.search(r">=(\d+) requests per gold action and >=(\d+) total",
                            protocol["calibration_split_rule"]["long_policy"])
    if not recommendation or not calibration:
        raise ValueError("Expected the documented long blind design and calibration support rule")
    requests_per_size = int(recommendation.group(1))
    min_per_action, min_total_calibration = map(int, calibration.groups())
    declared_calibration = dataset_manifest["counts"]["calibration"]
    envelope = protocol["support_envelope"]
    size_count, length_count = map(len, (envelope["task_count_buckets"], envelope["whole_request_token_buckets"]))
    minimum = protocol["statistics"]["long"]["minimum_families"]
    even, remainder = divmod(requests_per_size, length_count)
    balanced = [even + int(index < remainder) for index in range(length_count)]
    floor_full_grid = minimum * size_count * length_count
    return {"blind_design": {"recommended_requests_per_task_count": requests_per_size,
                             "recommended_total_requests": size_count * requests_per_size,
                             "illustrative_balanced_lengths_per_task_count": balanced,
                             "minimum_requests_to_support_all_size_by_length_cells": floor_full_grid,
                             "additional_requests_for_full_grid_if_each_request_is_a_distinct_family":
                                 max(0, floor_full_grid - size_count * requests_per_size),
                             "minimum_families_per_slice": minimum},
            "calibration_design": {"declared_long_calibration_requests": declared_calibration,
                                   "minimum_for_independent_long_thresholds": min_total_calibration,
                                   "minimum_requests_per_gold_action": min_per_action,
                                   "total_shortfall": max(0, min_total_calibration - declared_calibration),
                                   "current_data_can_cover_minimum_total": declared_calibration >= min_total_calibration}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    manifest, manifest_hash = read(DATA / "manifest.json")
    protocol, protocol_hash = read(PROTOCOL)
    plan = PLAN.read_bytes()
    source_hash = manifest["sha256"]["validation"]
    rows = reference_rows(DATA / "validation.jsonl", source_hash)
    if manifest["synthetic"] is not True or len(rows) != manifest["counts"]["validation"]:
        raise ValueError("Expected the frozen synthetic long validation panel")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate validation request IDs")
    result = {"scope": "dataset support only; frozen long validation and planning metadata",
              "device": "cpu", "validation_sha256": source_hash, "data_manifest_sha256": manifest_hash,
              "protocol_sha256": protocol_hash, "plan_sha256": sha256(plan).hexdigest(),
              "development": development_support(rows, protocol),
              **design_support(plan.decode("utf-8"), protocol, manifest)}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
