"""Check actual lookup attribution and family-based intervals on synthetic replays."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.replay_metrics import long_replay_intervals, measure_replay, summarize_replays


FAULTS = ("extra_lookup", "scope_changed", "extra_shared", "none")
PANEL = tuple((family, size, family < 12, FAULTS[family % len(FAULTS)])
              for family in range(36) for size in (2, 4, 8))


def task(index, action, query=None):
    return {"subtask_id": str(index), "action": action, "retrieval_query": query,
            "source_span": [2 * index, 2 * index + 1], "dependencies": []}


def replay(family, size, nonrag, fault):
    planned = [task(index, "skip" if index % 2 == 0 else "clarify") for index in range(size)]
    if not nonrag:
        planned[0] = task(0, "retrieve", "required")
    modes = {"skip": "direct", "retrieve": "retrieve", "clarify": "clarify"}
    reference = [{**row, "gold_action": row["action"], "expected_execution": modes[row["action"]]} for row in planned]
    if fault == "extra_lookup":
        planned.append(task(size, "retrieve", "extra"))
    elif fault == "scope_changed":
        planned[0] = {**task(0, "retrieve", "scope-drift"), "source_span": [1, 2]}
    elif fault == "extra_shared":
        # In a mixed request an extra task subscribes to an existing lookup.
        # In a non-RAG request a wrong retrieval and an extra task share a call.
        if nonrag:
            planned[0] = task(0, "retrieve", "shared-unnecessary")
        planned.append(task(size, "retrieve", planned[0]["retrieval_query"]))

    def complete(row, source, parents):
        return {"status": "completed", "result": source}

    plan = {"status": "classified_structural_only", "tasks": planned}
    direct_ids = [row["subtask_id"] for row in planned if row["action"] == "skip"]
    result = replay_dispatch(plan, str, complete=complete, direct_task_ids=direct_ids,
                             include_trace=True, max_concurrency=1)
    expected_values = {row["subtask_id"]: "required" if row["gold_action"] == "retrieve" else None
                       for row in reference if row["gold_action"] != "clarify"}
    checks = {key: row["result"] == expected_values[key] for row in result["tasks"]
              if (key := row["subtask_id"]) in expected_values and row["status"] == "completed"}
    return {**measure_replay(reference, plan, result, checks), "scenario_family_id": f"synthetic-{family}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    replay(*PANEL[0])
    first_ms = (perf_counter() - start) * 1000
    methods = {}
    fields = ("nonrag_retrieval_attempted", "nonrag_request_retrieval_attempted", "required_retrieval_attempted",
              "required_retrieval_verified_correct", "unique_retrieval_calls", "unbound_retrieval_calls",
              "unbound_retrieval_links", "requests_with_unbound_retrieval_links", "unfinished_requests")
    for method in ("aligned_control", "injected_structure_drift"):
        start = perf_counter()
        runs = [replay(family, size, nonrag, fault if method == "injected_structure_drift" else "none")
                for family, size, nonrag, fault in PANEL]
        summary = summarize_replays(runs)
        replay_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        intervals = long_replay_intervals(runs)
        interval_ms = (perf_counter() - start) * 1000
        methods[method] = {
            "executions": {field: summary["executions"][field] for field in fields},
            "exact_request_outcomes": summary["exact_request_outcomes"],
            "exact_request_outcomes_by_size": summary["exact_request_outcomes_by_size"],
            "intervals": intervals,
            "warm_replay_and_measure_ms": round(replay_ms, 3),
            "cluster_intervals_ms": round(interval_ms, 3),
        }

    control, injected = (methods[key] for key in ("aligned_control", "injected_structure_drift"))
    actual, intervals = injected["executions"], injected["intervals"]
    if (control["exact_request_outcomes"]["numerator"] != 108 or injected["exact_request_outcomes"]["numerator"] != 27
            or control["intervals"]["exact_request_outcomes"]["status"] != "degenerate_resampling"
            or [actual[key]["numerator"] for key in ("nonrag_request_retrieval_attempted", "nonrag_retrieval_attempted",
                                                   "required_retrieval_verified_correct")] != [27, 9, 54]
            or [actual[key] for key in ("unique_retrieval_calls", "unbound_retrieval_calls", "unbound_retrieval_links")]
            != [117, 54, 81]
            or intervals["exact_request_outcomes"]["clusters"] != 36
            or intervals["exact_request_outcomes"]["status"] != "ok"
            or intervals["nonrag_request_retrieval_attempted"]["clusters"] != 12
            or intervals["nonrag_request_retrieval_attempted"]["status"] != "insufficient_support"):
        raise ValueError("Actuation attribution or family support differs from the synthetic reference")

    evidence = {
        "scope": "synthetic local fixture replay; no model, calibration, independent test, or backend service",
        "device": f"CPU ({platform.machine()})", "precision": "no model arithmetic",
        "requests_per_method": len(PANEL), "tasks_per_method": sum(size for _, size, _, _ in PANEL),
        "family_count": len({family for family, *_ in PANEL}),
        "injected_cases": dict(Counter(fault for *_, fault in PANEL)), "cold_first_replay_ms": round(first_ms, 3),
        "panel_sha256": hashlib.sha256(json.dumps(PANEL).encode()).hexdigest(), "methods": methods,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
