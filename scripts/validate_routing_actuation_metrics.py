"""Verify proposed routes, actual lookup attempts, and checked results on synthetic replays."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.replay_metrics import measure_replay, summarize_replays
from validate_scoped_retrieval_grounding import make_cases, panel_sha256, run_case


def task(key, action, query=None, parent=()):
    return {"subtask_id": key, "action": action, "retrieval_query": query, "dependencies": parent}


def reference(key, action, execution):
    return {"subtask_id": key, "gold_action": action, "expected_execution": execution}


def mixed_status_probe():
    plan = {
        "status": "classified_structural_only",
        "tasks": [
            task("ask-1", "retrieve", "shared-timeout"),
            task("ask-2", "retrieve", "shared-timeout"),
            task("ask-3", "retrieve", "blocked-query", ("ask-1",)),
            task("text-1", "retrieve", "unnecessary"),
            task("text-2", "retrieve", "blocked-misfire", ("ask-1",)),
            task("live", "skip"),
            task("unclear", "clarify"),
            task("text-3", "skip"),
        ],
    }
    gold = [reference(key, "retrieve", "retrieve") for key in ("ask-1", "ask-2", "ask-3")]
    gold.extend(reference(key, "skip", "direct") for key in ("text-1", "text-2", "text-3"))
    gold.extend((reference("live", "skip", "live_tool"), reference("unclear", "clarify", "clarify")))

    def retrieve(query):
        if query == "shared-timeout":
            raise TimeoutError("synthetic timeout")
        if query != "unnecessary":
            raise AssertionError("A blocked lookup was scheduled")
        return "retrieval fixture"

    def complete(row, source, parents):
        return {"status": "completed", "result": {"source": source}}

    observed = replay_dispatch(plan, retrieve, tool_fixtures={"live": lambda: "read-only fixture"},
                              direct_task_ids=("text-3",), complete=complete, include_trace=True)
    measured = summarize_replays([measure_replay(gold, plan, observed, {"text-1": True, "live": True})])
    counters = measured["executions"]
    expected = {
        "required_retrieval_attempted": (2, 3), "required_retrieval_prepared": (0, 3),
        "required_retrieval_verified_correct": (0, 3), "nonrag_retrieval_attempted": (1, 5),
        "skip_correct": (1, 4), "clarify_correct": (1, 1), "unfinished_subtasks": (5, 8),
    }
    for key, (numerator, denominator) in expected.items():
        if (counters[key]["numerator"], counters[key]["denominator"]) != (numerator, denominator):
            raise ValueError(f"Mixed-stage evidence calculation changed: {key}")
    if counters["unique_retrieval_calls"] != 2 or counters["unknown_completed_outputs"] != 1:
        raise ValueError("Shared timeout or unknown result was miscounted")
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/run-3/tokenizer"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    load_ms = (perf_counter() - start) * 1000
    cases = list(make_cases())
    start = perf_counter()
    run_case(cases[0], tokenizer, "complete_scoped", include_trace=True)
    first_ms = (perf_counter() - start) * 1000
    results = {}
    for method in ("complete_scoped", "scoped_top2", "citation_only"):
        start = perf_counter()
        readouts = [run_case(case, tokenizer, method, include_trace=True)[1] for case in cases]
        results[method] = summarize_replays(readouts)
        results[method]["warm_batch_total_ms"] = round((perf_counter() - start) * 1000, 2)
    evidence = {
        "scope": "synthetic offline execution measurement; proposed actions were fixture declarations, not model decisions",
        "device": "cpu", "precision": None, "cold_tokenizer_load_ms": round(load_ms, 2), "cold_first_replay_ms": round(first_ms, 2),
        "requests": len(cases), "subtasks": sum(len(case["texts"]) for case in cases), "panel_sha256": panel_sha256(cases),
        "mixed_status_probe": mixed_status_probe(), "results": results,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
