"""Report exactly which frozen raw validation metrics still need improvement."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from enterprise_router.protocol import final_action_metrics, gate_results, nearest_rank_percentile
from enterprise_router.runtime import LABELS


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def bind(reference, observed, label):
    expected = {row["id"]: row for row in reference}
    actual = {row["id"]: row for row in observed}
    if len(expected) != len(reference) or len(actual) != len(observed) or expected.keys() != actual.keys():
        raise ValueError(f"{label} IDs differ from the frozen validation data")
    return [(row, actual[row["id"]]) for row in reference]


def artifact_identity(short, long):
    first, second = (evidence.get("checkpoint_artifacts_sha256") for evidence in (short, long))
    required = {"model.safetensors", "schema.json", "rl_agent_config.json", "encoder/config.json"}
    for value in (first, second):
        if value is None:
            continue
        if (not isinstance(value, dict) or not required <= value.keys()
                or not any(key.startswith("tokenizer/") for key in value)
                or any(not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha) for sha in value.values())):
            raise ValueError("Malformed checkpoint artifact identity")
    if first is not None and second is not None:
        if first != second:
            raise ValueError("Short and long checkpoint artifact hashes differ")
        return {"status": "hashes_match", "sha256": first}
    if Path(short["model"]).name != Path(long["checkpoint"]).name:
        raise ValueError("Short and long reports reference different checkpoint names")
    return {"status": "missing_artifact_hashes"}


def bind_subtasks(expected, reported):
    identities = [task["subtask_id"] for task in expected]
    if len(set(identities)) != len(identities) or identities != [task["subtask_id"] for task in reported]:
        raise ValueError("Long subtask ordering or identity differs from the frozen validation data")
    for gold, row in zip(expected, reported, strict=True):
        action, matched = row["final_action"], row["structure_matched"]
        if (row["gold_action"] != gold["gold_action"] or type(matched) is not bool or row["fallback_used"] is not False
                or action not in (*LABELS, "missing") or matched != (action != "missing")):
            raise ValueError(f"Invalid raw subtask evidence for {row['subtask_id']}")
        yield {"gold_action": gold["gold_action"], "final_action": action, "structure_matched": matched, "fallback_used": False}


def reference_rows(path, expected_hash):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Validation input identity differs: {path}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if any(row["split"] != "validation" for row in rows):
        raise ValueError(f"Non-validation data in the reference: {path}")
    return rows


def audit(short_data, long_data, short_reference, long_reference):
    short = short_data["results"][-1]
    identity = artifact_identity(short, long_data)
    if short_data["split"] != "validation" or long_data["data_split"] != "validation":
        raise ValueError("Expected validation evidence")
    if long_data["smoke"] or long_data["policy"] != "raw" or len(short["predictions"]) != 240 or long_data["rows"] != 80:
        raise ValueError("Expected the complete, raw frozen validation runs")
    truncated = short["truncated_rows"]
    if type(truncated) is not int or not 0 <= truncated <= len(short["predictions"]):
        raise ValueError("Invalid short input coverage count")
    long = long_data["runs"]["8"]
    if len(long["requests"]) != 80 or set(long["complete_requests"]) != {"all", "2", "4", "8"}:
        raise ValueError("Incomplete long request buckets")
    short_rows = []
    for gold, item in bind(short_reference, short["predictions"], "Short request"):
        if gold["label"] != item["gold"] or item["raw_action"] not in LABELS:
            raise ValueError(f"Invalid raw short prediction: {gold['id']}")
        short_rows.append({"gold_action": gold["label"], "final_action": item["raw_action"], "fallback_used": False})
    short_gates = gate_results(final_action_metrics(short_rows), POLICY_THRESHOLDS)
    grouped = defaultdict(list)
    elapsed_by_size = defaultdict(list)
    tasks = []
    requests = []
    for gold, row in bind(long_reference, long["requests"], "Long request"):
        gold_count = gold["gold_subtask_count"]
        if len(row["tasks"]) != gold_count or row["task_count"] != gold_count:
            raise ValueError(f"Missing subtask evidence: {row['id']}")
        if any(row[field] != gold[expected] for field, expected in (
                ("gold_action", "summary_action"), ("scenario_family_id", "scenario_family_id"),
                ("token_bucket", "target_token_bucket"))):
            raise ValueError(f"Frozen long request metadata differs: {row['id']}")
        extra, elapsed = row["extra_tasks"], row["elapsed_ms"]
        if type(extra) is not int or extra < 0 or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"Bad counts or latency for {row['id']}")
        audited = list(bind_subtasks(gold["subtasks"], row["tasks"]))
        tasks.extend(audited)
        correct = extra == 0 and all(task["gold_action"] == task["final_action"] for task in audited)
        unfinished = extra > 0 or any(task["final_action"] == "missing" for task in audited)
        if row["complete"] is not correct or row["unfinished"] is not unfinished or row["fallback_used"] is not False:
            raise ValueError(f"Inconsistent raw completion or budget evidence for {row['id']}")
        requests.append({"gold_action": gold["summary_action"], "final_action": row["final_action"],
                         "unfinished": unfinished, "fallback_used": False})
        grouped["all"].append(correct)
        grouped[str(gold_count)].append(correct)
        elapsed_by_size[str(gold_count)].append(elapsed)
    completion = {}
    for name, row in long["complete_requests"].items():
        decisions = grouped[name]
        if (sum(decisions), len(decisions)) != (row["correct"], row["total"]):
            raise ValueError(f"Completion tally drift: {name}")
        estimate = sum(decisions) / len(decisions)
        completion[name] = {"passed": estimate >= .80, "estimate": estimate, "minimum": .80}
    budget_rules = {key: POLICY_THRESHOLDS[key] for key in ("fallback_rate", "unfinished_rate")}
    long_gates = {
        "subtask": gate_results(final_action_metrics(tasks), POLICY_THRESHOLDS),
        "request_budget": gate_results(final_action_metrics(requests), budget_rules),
        "completion": completion,
    }
    failed = [f"short:{metric}" for metric, row in short_gates.items() if not row["passed"]]
    failed.extend(f"long:{group}:{metric}" for group, metrics in long_gates.items() for metric, row in metrics.items()
                  if not row["passed"])
    latency = {}
    for name, budget in (("2", 125), ("4", 245), ("8", 760)):
        p95 = nearest_rank_percentile(elapsed_by_size[name], .95)
        if long["complete_requests"][name]["p95_ms"] != p95:
            raise ValueError(f"Reported P95 disagrees with request timings: {name}")
        latency[name] = {"p95_ms": p95, "budget_ms": budget, "within_recorded_budget": p95 <= budget}
    return {"checkpoint": Path(short["model"]).name, "short": short_gates, "long": long_gates,
            "long_batch8_p95": latency, "failed_quality_gates": failed,
            "raw_validation_quality_passed": not failed,
            "checkpoint_identity": identity,
            "short_truncated_rows": truncated,
            "evaluation_runtime": {
                "short": {"device": short.get("device"), "precision": short_data.get("precision"),
                          "cold_load_seconds": short.get("model_load_seconds"), "warmup_batches": short_data.get("warmup_batches"),
                          "warm_forward_total_seconds": short.get("forward_total_seconds")},
                "long": {"device": long_data.get("device"), "precision": long_data.get("precision"),
                         "cold_load_seconds": long_data.get("model_load_seconds"), "warmup_requests": long_data.get("warmup_per_mode")},
            },
            "raw_quality_and_artifact_identity_passed": not failed and not truncated and identity["status"] == "hashes_match",
            "scope": "frozen development metrics; semantic, calibration and independent acceptance remain separate"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", type=Path, required=True)
    parser.add_argument("--long", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    short, short_sha = read(args.short)
    long, long_sha = read(args.long)
    short_reference = reference_rows(Path("data-v3/validation.jsonl"), short["sha256"])
    long_reference = reference_rows(Path("data-v3-long/validation.jsonl"), long["data_sha256"])
    result = {**audit(short, long, short_reference, long_reference), "evidence_sha256": {"short": short_sha, "long": long_sha}}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
