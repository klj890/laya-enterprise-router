"""Exercise local routing and generation handoffs with synthetic backend fixtures."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient

from enterprise_router.candidate_selection import choose
from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.pilot_verifiers import verify_output
from enterprise_router.serve import create_app


CONSTRAINTS = dict(quality_min=.90, critical_max=.01, latency_max_ms=100, currency="simulated")
ESTIMATES = [
    {"candidate_config_id": name, "quality_pass_probability": quality, "critical_failure_probability": .005,
     "total_latency_p95_ms": latency, "expected_total_cost": cost, "currency": "simulated"}
    for name, quality, latency, cost in (("weak", .8, 10, 3), ("low", .95, 25, 20), ("fixed", .99, 40, 35))
]


def task(key, action, query=None, parents=()):
    return {"subtask_id": key, "action": action, "retrieval_query": query, "dependencies": parents}


def replay(plan, *, direct, tools=None, budget=200, failures=None, backend_timeouts=()):
    tools = tools or {}
    failures = failures or {}
    costs = dict.fromkeys(("router", "retrieval", "tools", "generation", "verification", "retry"), 0)
    times = Counter()
    counts = Counter()
    lock = threading.Lock()
    accepted_generation = 0

    def retrieve(query):
        started = time.perf_counter()
        try:
            if query in backend_timeouts:
                raise TimeoutError("synthetic retrieval deadline")
            return {"kind": "enterprise", "query": query}
        finally:
            with lock:
                costs["retrieval"] += 10
                times["retrieval_sum_ms"] += (time.perf_counter() - started) * 1000

    def tool(key, result):
        began = time.perf_counter()
        try:
            if failures.get(key) == "tool_timeout":
                raise TimeoutError("synthetic tool deadline")
            return result
        finally:
            costs["tools"] += 5
            times["tool_sum_ms"] += (time.perf_counter() - began) * 1000

    def complete(subtask, source, parent_answers):
        nonlocal accepted_generation
        key = subtask["subtask_id"]
        failure = failures.get(key)
        attempts = 2 if failure == "first_timeout" else 1
        for attempt in range(attempts):
            began = time.perf_counter()
            eligible = [option for option in ESTIMATES if option["expected_total_cost"] <= budget - accepted_generation]
            choice = choose(eligible, **CONSTRAINTS)["candidate_config_id"]
            times["selection_sum_ms"] += (time.perf_counter() - began) * 1000
            if choice is None:
                counts["budget_unassigned"] += 1
                return {"status": "timeout" if attempt else "abstained", "reason": "generation_budget_exhausted"}
            selected = next(row for row in eligible if row["candidate_config_id"] == choice)
            allocated = selected["expected_total_cost"]
            accepted_generation += allocated
            costs["retry" if attempt else "generation"] += allocated
            counts["generation_attempts"] += 1
            counts["retry_attempts"] += bool(attempt)
            if attempt == 0 and failure == "first_timeout":
                counts["generation_timeouts"] += 1
                continue
            expected_source = None
            if subtask["action"] == "retrieve":
                expected_source = {"kind": "enterprise", "query": subtask["retrieval_query"]}
            elif key in tools:
                expected_source = tools[key]
            # The fixture checks wiring. The simulated generator builds its
            # output from observed source and parent values, never from the expected answer.
            start = time.perf_counter()
            observed = {"task": key, "source": source, "parents": {index: result["task"] for index, result in parent_answers.items()}}
            output = "{}" if failure == "bad_answer" else json.dumps(observed)
            times["generation_sum_ms"] += (time.perf_counter() - start) * 1000
            verifier = {"kind": "strict_json_exact_v1", "expected": {
                "task": key, "source": expected_source, "parents": {index: index for index in subtask["dependencies"]}}}
            start = time.perf_counter()
            verdict = verify_output(output, verifier)
            times["verification_sum_ms"] += (time.perf_counter() - start) * 1000
            costs["verification"] += 2
            counts["verified" if verdict["status"] == "pass" else "verification_failures"] += 1
            if verdict["status"] != "pass":
                return {"status": "failed", "reason": "verification_failed"}
            return {"status": "completed", "result": observed, "candidate_config_id": choice}
        raise AssertionError("Synthetic attempt loop did not terminate")

    began = time.perf_counter()
    tool_callbacks = {key: lambda key=key, result=result: tool(key, result) for key, result in tools.items()}
    dispatch = replay_dispatch(plan, retrieve, tool_fixtures=tool_callbacks,
                               max_concurrency=2, complete=complete, direct_task_ids=direct)
    elapsed = (time.perf_counter() - began) * 1000
    if accepted_generation > budget or counts["verified"] != sum(row["status"] == "completed" for row in dispatch["tasks"]):
        raise ValueError("Dispatch did not retain the generation budget or verification result")
    rows = [{key: value for key, value in row.items() if key != "result"} for row in dispatch["tasks"]]
    return {"tasks": rows, "request_completed": bool(rows) and all(row["status"] == "completed" for row in rows),
            "retrieval_dispatches": dispatch["rag_dispatch_count"], "tool_dispatches": dispatch["tool_dispatch_count"],
            "generation_budget": budget, "generation_cost_with_retries": accepted_generation,
            "events": {key: counts[key] for key in ("generation_attempts", "retry_attempts", "generation_timeouts",
                                                     "verified", "verification_failures", "budget_unassigned")},
            "simulated_costs": costs, "simulated_cost_total": sum(costs.values()),
            "local_elapsed_ms": elapsed, "fixture_stage_sums_ms": dict(times)}


def fixture_scenarios():
    return {
        "verified_eight": ([task("1", "retrieve", "rule"), task("2", "retrieve", "rule"),
                            task("3", "retrieve", "follow-up", ("1", "2")), task("4", "skip", parents=("2",)),
                            task("5", "skip"), task("6", "skip", parents=("4",)),
                            task("7", "retrieve", "rule", ("3",)), task("8", "skip", parents=("7",))],
                           dict(direct=("5", "6", "8"), tools={"4": {"kind": "tool", "value": 7}},
                                failures={"3": "first_timeout"}),
                           ["completed"] * 8, (2, 1, 9)),
        "source_and_completion_failures": ([task("1", "retrieve", "known"), task("2", "retrieve", "known"),
                                            task("3", "retrieve", "upstream timeout"),
                                            task("4", "retrieve", "blocked by verification", ("1",)),
                                            task("5", "retrieve", "blocked by retrieval", ("3",)),
                                            task("6", "clarify"), task("7", "skip")],
                                           dict(direct=(), failures={"1": "bad_answer"}, backend_timeouts=("upstream timeout",)),
                                           ["failed", "completed", "timeout", "dependency_blocked", "dependency_blocked",
                                            "awaiting_input", "handoff"], (2, 0, 2)),
        "budget_exhaustion": ([task("1", "skip"), task("2", "skip"), task("3", "retrieve", "blocked", ("2",))],
                              dict(direct=("1", "2"), budget=25), ["completed", "abstained", "dependency_blocked"], (0, 0, 1)),
        "retry_exhaustion": ([task("1", "skip"), task("2", "retrieve", "blocked", ("1",))],
                             dict(direct=("1",), failures={"1": "first_timeout"}, budget=25),
                             ["timeout", "dependency_blocked"], (0, 0, 1)),
        "tool_timeout": ([task("1", "skip"), task("2", "retrieve", "blocked", ("1",))],
                         dict(direct=(), tools={"1": {"kind": "tool", "value": 7}}, failures={"1": "tool_timeout"}),
                         ["timeout", "dependency_blocked"], (0, 1, 0)),
    }


def checkpoint_smoke(model, device):
    content = "1. 查公司内部请购复验标准。\n2. 将给出的标题『采购记录』译成英文。"
    with TestClient(create_app(model, device, long_task=True)) as client:
        if client.get("/health").json() != {"ready": True, "device": device}:
            raise ValueError("Local model was not ready")
        response = client.post("/route", json={"state": [{"role": "user", "content": content}]})
        response.raise_for_status()
        body = response.json()
    plan = body["long_request"]
    if len(plan["tasks"]) != 2 or body["rag_dispatch_count"] or body["external_rag_call_count"]:
        raise ValueError("Expected two local route decisions without external dispatch")
    result = replay(plan, direct=("subtask-2",), budget=60)
    return {"raw_choices": [row["model_choice"] for row in plan["tasks"]],
            "routed_actions": [row["action"] for row in plan["tasks"]], "routing_ms": plan["timing"]["total_ms"],
            "synthetic_downstream": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output file")
    scenarios = {}
    for name, (tasks, options, expected, calls) in fixture_scenarios().items():
        result = replay({"status": "classified_structural_only", "tasks": tasks}, **options)
        observed = (result["retrieval_dispatches"], result["tool_dispatches"], result["events"]["generation_attempts"])
        if [row["status"] for row in result["tasks"]] != expected or observed != calls:
            raise ValueError(f"Synthetic joint replay failed: {name}")
        scenarios[name] = result
    smoke = checkpoint_smoke(args.model, args.device)
    with (args.model / "model.safetensors").open("rb") as model:
        checkpoint_sha = hashlib.file_digest(model, "sha256").hexdigest()
    report = {"scope": "real checkpoint routing and synthetic retrieval, tool, generation, verification, retry, and pricing fixtures",
              "checkpoint_sha256": checkpoint_sha, "device": args.device, "precision": "fp32",
              "simulated_generation_unit_cost": 20, "fixtures": scenarios, "real_checkpoint_route": smoke}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
