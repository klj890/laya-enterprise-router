"""Replay the same synthetic dependency chains with and without a shared deadline."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter
from unittest.mock import patch

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.replay_metrics import measure_replay, summarize_replays


DEADLINE = 10
# Expected prefix completed, retrieval attempts, tool calls, and completion calls with a deadline.
VARIANTS = {
    "on_time": (None, 1, 1, None),
    "retry_on_time": (None, 2, 1, None),
    "expired_at_entry": (0, 0, 0, 0),
    "late_retrieval": (0, 1, 0, 0),
    "late_retry": (0, 2, 0, 0),
    "late_tool": (1, 1, 1, 1),
    "late_completion": (1, 1, 1, 2),
}


def chain(size):
    modes = ("retrieve", "live_tool", *("direct" for _ in range(size - 2)))
    tasks = [{"subtask_id": str(index), "action": "retrieve" if mode == "retrieve" else "skip",
              "dependencies": [str(index - 1)] if index else [],
              "retrieval_query": "synthetic-lookup" if mode == "retrieve" else None}
             for index, mode in enumerate(modes)]
    reference = [{**row, "gold_action": row["action"], "expected_execution": mode}
                 for row, mode in zip(tasks, modes, strict=True)]
    return {"status": "classified_structural_only", "tasks": tasks}, reference


def evaluate(size, variant, enabled):
    plan, reference = chain(size)
    now = DEADLINE if variant == "expired_at_entry" else 0
    callbacks = []
    reads = 0

    def advance(stage, deadline):
        nonlocal now
        callbacks.append((stage, deadline))
        now = DEADLINE if stage == variant else now + 0.1

    def retrieve(query, *, deadline=None):
        nonlocal reads
        reads += 1
        advance("late_retrieval" if reads == 1 else "late_retry", deadline)
        if reads == 1 and variant in ("retry_on_time", "late_retry"):
            raise TimeoutError
        return query

    def tool(*, deadline=None):
        advance("late_tool", deadline)
        return "synthetic-live"

    def complete(task, source, parents, *, deadline=None):
        index = int(task["subtask_id"])
        advance("late_completion" if index == 1 else "other_completion", deadline)
        prior = parents.get(str(index - 1), ())
        return {"status": "completed", "result": (*prior, source)}

    deadline = DEADLINE if enabled else None
    with patch("enterprise_router.long_dispatch.monotonic", side_effect=lambda: now):
        result = replay_dispatch(plan, retrieve, tool_fixtures={"1": tool}, complete=complete,
                                 direct_task_ids=tuple(str(key) for key in range(2, size)),
                                 max_concurrency=1, max_retrieval_retries=1, include_trace=True, deadline=deadline)

    prefix, attempts, tools, completions = VARIANTS[variant] if enabled else (
        size, 2 if variant in ("retry_on_time", "late_retry") else 1, 1, size)
    prefix = size if prefix is None else prefix
    completions = size if completions is None else completions
    observed_statuses = [row["status"] for row in result["tasks"]]
    expected_statuses = ["completed"] * prefix
    if prefix < size:
        expected_statuses += ["timeout", *(["dependency_blocked"] * (size - prefix - 1))]
    if (observed_statuses != expected_statuses or reads != attempts or result["rag_attempt_count"] != attempts
            or result["tool_dispatch_count"] != tools or any(seen != deadline for _, seen in callbacks)
            or sum(row["completion_called"] for row in result["execution_trace"]) != completions
            or len(callbacks) != attempts + tools + completions
            or any("result" in row for row in result["tasks"][prefix:])
            or (prefix < size and result["tasks"][prefix].get("reason") != "request_deadline_exceeded")):
        raise ValueError(f"Unexpected dispatch behavior for {(size, variant, enabled)}: {observed_statuses}")

    values = ("synthetic-lookup", "synthetic-live", *(None for _ in range(size - 2)))
    verification = {row["subtask_id"]: row["result"] == values[:index + 1]
                    for index, row in enumerate(result["tasks"][:prefix])}
    if not all(verification.values()):
        raise ValueError(f"Incorrect preserved result for {(size, variant, enabled)}")
    return measure_replay(reference, plan, result, verification), observed_statuses, completions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = [(size, variant) for size in (2, 4, 8) for variant in VARIANTS]
    start = perf_counter()
    evaluate(2, "on_time", True)
    first_ms = (perf_counter() - start) * 1000
    methods = {}
    for method, enabled in (("deadline_disabled", False), ("shared_deadline", True)):
        start = perf_counter()
        runs = [evaluate(size, variant, enabled) for size, variant in cases]
        elapsed_ms = (perf_counter() - start) * 1000
        methods[method] = {
            "warm_panel_replay_and_measure_ms": round(elapsed_ms, 3),
            "metrics": summarize_replays([row for row, _, _ in runs]),
            "task_status_counts": dict(Counter(status for _, statuses, _ in runs for status in statuses)),
            "completion_callback_calls": sum(calls for _, _, calls in runs),
        }
    panel = {"deadline_simulated_value": DEADLINE, "variants": VARIANTS,
             "chains": {size: chain(size)[1] for size in (2, 4, 8)}}
    evidence = {"scope": "synthetic local development; simulated monotonic time; no model or backend service",
                "device": f"CPU ({platform.machine()})", "numeric_precision": "no model arithmetic",
                "case_count_per_method": len(cases), "task_count_per_method": sum(size for size, _ in cases),
                "cold_first_replay_ms": round(first_ms, 3),
                "panel_sha256": hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
                "methods": methods}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(evidence, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
