"""Compare request and subtask routes on the frozen long validation split."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.long_route import classify_request, classify_states
from enterprise_router.protocol import cluster_bootstrap_interval, final_action_metrics, gate_results, nearest_rank_percentile
from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from enterprise_router.runtime import checkpoint_artifact_hashes, load_agent, load_deployment_policy, load_questions


def latency(rows):
    values = [row["elapsed_ms"] for row in rows]
    return {"p50_ms": nearest_rank_percentile(values, .50), "p95_ms": nearest_rank_percentile(values, .95)}


def run(agent, questions, policy, rows, batch_size):
    records = []
    for row in rows:
        start = time.perf_counter()
        if batch_size == 0:
            decisions, timing = classify_states(agent, questions, [row["state"]], policy, 1,
                                                require_coverage=False)
            result = {"status": "whole_request_baseline", "action": decisions[0]["action"],
                      "tasks": [], "timing": timing}
        else:
            result = classify_request(agent, questions, row["state"], policy, batch_size)
        predicted = {task["subtask_id"]: task for task in result["tasks"]}
        tasks = []
        for expected in row["subtasks"]:
            actual = predicted.get(expected["subtask_id"])
            matched = (actual is not None
                       and all(actual[key] == expected[key] for key in ("text", "source_span", "dependencies"))
                       and all(constraint.split("=", 1)[1] in actual["shared_context"]
                               for constraint in expected["shared_constraints"] if constraint.startswith("租户=")))
            action = actual["action"] if matched else "missing"
            tasks.append({"subtask_id": expected["subtask_id"], "gold_action": expected["gold_action"],
                          "final_action": action, "structure_matched": matched,
                          "fallback_used": bool(matched and actual["fallback_used"])})
        extra = len(set(predicted) - {task["subtask_id"] for task in tasks})
        record = {
            "id": row["id"], "task_count": row["gold_subtask_count"],
            "scenario_family_id": row["scenario_family_id"],
            "token_bucket": row["target_token_bucket"], "gold_action": row["summary_action"],
            "final_action": result["action"], "status": result["status"], "reason": result.get("reason"),
            "elapsed_ms": (time.perf_counter() - start) * 1000, "timing": result.get("timing"),
            "tasks": tasks if batch_size else [], "extra_tasks": extra,
            "fallback_used": any(task["fallback_used"] for task in predicted.values())
            if batch_size else decisions[0]["fallback_used"],
            "unfinished": (extra > 0 or any(task["final_action"] in ("missing", "abstain") for task in tasks))
            if batch_size else result["action"] in ("abstain", "unsupported"),
            "complete": (extra == 0 and all(task["gold_action"] == task["final_action"] for task in tasks))
            if batch_size else None,
        }
        if batch_size:
            replay = replay_dispatch(result, lambda _: {"source": "simulation"})
            record["offline_dispatches"] = replay["rag_dispatch_count"]
            record["offline_task_status"] = {
                task["subtask_id"]: task["status"] for task in replay["tasks"]
            }
        records.append(record)
    return records


def summarize(records, batch_size):
    metrics = final_action_metrics(records)
    report = {"request_summary_metrics": metrics, "latency": latency(records), "requests": records}
    if not batch_size:
        return report
    tasks = [task for row in records for task in row["tasks"]]
    task_metrics = final_action_metrics(tasks)
    groups = defaultdict(list)
    for row in records:
        groups[row["task_count"]].append(row)
    completion = {}
    for key, rows in [("all", records), *sorted(groups.items())]:
        count = sum(row["complete"] for row in rows)
        completion[str(key)] = {
            "correct": count, "total": len(rows), "passed": count / len(rows) >= .80,
            "interval": cluster_bootstrap_interval([
                {"scenario_family_id": row["scenario_family_id"], "numerator": int(row["complete"]),
                 "denominator": 1} for row in rows
            ]),
            **latency(rows),
        }
    report.update({"subtask_metrics": task_metrics, "subtask_gates": gate_results(task_metrics, POLICY_THRESHOLDS),
                   "complete_requests": completion,
                   "request_budget_gates": gate_results(metrics, {
                       name: POLICY_THRESHOLDS[name] for name in ("fallback_rate", "unfinished_rate")
                   }),
                   "structural_misses": sum(not task["structure_matched"] for task in tasks),
                   "extra_tasks": sum(row["extra_tasks"] for row in records),
                   "offline_retrieval_dispatches": sum(row["offline_dispatches"] for row in records)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data-dir", default=Path("data-v3-long"), type=Path)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--batch-sizes", nargs="+", type=int, choices=(0, 1, 2, 4, 8), default=[0, 1, 2, 4, 8])
    parser.add_argument("--limit", type=int, help="Restrict to this many rows for a smoke run")
    parser.add_argument("--raw", action="store_true", help="Offline raw predictions without deployment policy")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.limit is not None and args.limit < 1:
        parser.error("requires an unused output path and a positive limit")
    path = args.data_dir / "validation.jsonl"
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Expected nonempty validation-only rows")
    rows = rows[:args.limit]
    questions = load_questions(args.model / "schema.json")
    policy = None if args.raw else load_deployment_policy(args.model / "policy.json")
    artifacts = checkpoint_artifact_hashes(args.model)
    started = time.perf_counter()
    agent = load_agent(args.model, args.device)
    load_seconds = time.perf_counter() - started
    report = {"data_sha256": hashlib.sha256(data).hexdigest(), "data_split": "validation",
              "rows": len(rows), "smoke": args.limit is not None, "checkpoint": str(args.model),
              "checkpoint_artifacts_sha256": artifacts,
              "device": str(agent.device), "precision": "fp32", "warmup_per_mode": 2,
              "policy": "raw" if args.raw else "checkpoint", "model_load_seconds": load_seconds, "runs": {}}
    for size in dict.fromkeys(args.batch_sizes):
        run(agent, questions, policy, [rows[0]] * 2, size)
        report["runs"][str(size)] = summarize(run(agent, questions, policy, rows, size), size)
        print(f"validation rows={len(rows)} batch_size={size} latency={report['runs'][str(size)]['latency']}", flush=True)
    if checkpoint_artifact_hashes(args.model) != artifacts:
        raise ValueError("Checkpoint artifacts changed during long validation")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    if "1" in report["runs"]:
        serial = report["runs"]["1"]["requests"]
        report["batch_disagreements_vs_serial"] = {
            size: {
                "request_actions": sum(left["final_action"] != right["final_action"]
                                       for left, right in zip(serial, details["requests"], strict=True)),
                "subtask_actions": sum(first["final_action"] != second["final_action"]
                                       for left, right in zip(serial, details["requests"], strict=True)
                                       for first, second in zip(left["tasks"], right["tasks"], strict=True)),
            }
            for size, details in report["runs"].items() if size not in ("0", "1")
        }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
