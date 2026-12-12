"""Measure local routing, including queueing, on synthetic resident workloads."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import threading
import time

import torch

from enterprise_router.long_route import classify_request, classify_states
from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.runtime import load_agent, load_deployment_policy, load_questions, synchronize
from independent_long_development import build_requests
from validate_crossed_evidence_relevance import digest


MODES = {"L0_full": None, "L1_serial": 1, "L2_batch": 8}
BUDGET_MS = {"short": 60, "mixed_2": 125, "mixed_4": 245, "mixed_8": 760}
SHORT_TEXTS = (
    "查公司内网的采购审批标准。", "把已有的标题『读数统计』翻译成英文。",
    "请说明它需要哪种方式。", "请从只读看板取当前未完成数。",
)


def workload(tokenizer):
    groups = {"short": [[{"role": "user", "content": text}] for text in SHORT_TEXTS]}
    for name, repetitions, expected in (("long_single", 14, range(60, 100)), ("single_over_checkpoint", 28, range(140, 160))):
        groups[name] = []
        for text in SHORT_TEXTS:
            prefix = "背景仅作参考。" * repetitions
            content = f"{prefix}\n{text}"
            tokens = len(tokenizer(content, add_special_tokens=False)["input_ids"])
            if tokens not in expected:
                raise ValueError(f"Unexpected input token count for {name}: {tokens}")
            groups[name].append([{"role": "user", "content": content}])
    panel = build_requests()
    for size in (2, 4, 8):
        groups[f"mixed_{size}"] = []
        seen = set()
        for row in panel:
            if len(row["subtasks"]) != size or row["scenario_family_id"] in seen:
                continue
            seen.add(row["scenario_family_id"])
            groups[f"mixed_{size}"].append(row["state"])
            if len(seen) == 4:
                break
    if any(len(scenarios) != 4 for scenarios in groups.values()):
        raise ValueError("Every workload must contain four distinct sources")
    return groups


def measure_action(agent, questions, policy, state, batch_size):
    if batch_size is not None:
        plan = classify_request(agent, questions, state, policy, batch_size)
        if plan["path"] == "long" or plan["status"] == "unsupported":
            decisions = tuple((task["model_choice"], task["action"]) for task in plan["tasks"])
            return plan["status"], plan.get("reason"), decisions, plan.get("timing", {})
    decisions, timing = classify_states(agent, questions, [state], policy, 1, require_coverage=batch_size is not None)
    if not decisions:
        return "unsupported", "classifier_context_would_truncate", (), timing
    return ("one_shot", None, tuple((row["model_choice"], row["action"]) for row in decisions), timing)


def distribution(values):
    return {name: nearest_rank_percentile(values, quantile) for name, quantile in (("p50", .5), ("p95", .95))}


def cell(agent, questions, policy, scenarios, batch_size, concurrency, count, device):
    lock = threading.Lock()
    barrier = threading.Barrier(concurrency)

    def one(index):
        barrier.wait()
        ready = time.perf_counter()
        with lock:
            running = time.perf_counter()
            status, reason, actions, timing = measure_action(agent, questions, policy, scenarios[index], batch_size)
            synchronize(device)
            finished = time.perf_counter()
        return index, ready, running, finished, status, reason, actions, timing

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = []
        for offset in range(0, count, concurrency):
            futures = [pool.submit(one, (offset + i) % len(scenarios)) for i in range(concurrency)]
            rows.extend(future.result() for future in futures)
    signatures = {}
    drift = 0
    for index, _, _, _, status, reason, decisions, _ in rows:
        recorded = signatures.setdefault(index, (status, reason, decisions))
        drift += recorded != (status, reason, decisions)
    elapsed = max(row[3] for row in rows) - min(row[1] for row in rows)
    return {"requests": len(rows), "requests_per_second": len(rows) / elapsed,
            "total_ms": distribution([(row[3] - row[1]) * 1000 for row in rows]),
            "queue_ms": distribution([(row[2] - row[1]) * 1000 for row in rows]),
            "service_ms": distribution([(row[3] - row[2]) * 1000 for row in rows]),
            "forward_ms": distribution([row[7].get("forward_ms", 0) for row in rows]),
            "statuses": Counter(row[4] for row in rows),
            "unsupported_reasons": Counter(row[5] for row in rows if row[5]),
            "requests_with_truncation_signal": sum(bool(row[7].get("truncated_rows")) for row in rows),
            "encoded_rows": sum(row[7].get("encoded_rows", 0) for row in rows),
            "encoded_tokens": sum(row[7].get("encoded_tokens", 0) for row in rows),
            "decision_drift_in_cell": drift, "mean_subtask_decisions": sum(len(row[6]) for row in rows) / len(rows)}, signatures


def boundaries(agent, questions, policy):
    huge = "背景条目仅批注。\n" * 650
    tasks = "\n".join(f"{index}. 查看条目。" for index in range(1, 10))
    previous = [{"role": "user", "content": "此前材料只作补充说明。\n" * 60}]
    cases = {
        "request_budget": ([{"role": "user", "content": huge}], "request_token_budget_exceeded"),
        "task_count": ([{"role": "user", "content": tasks}], "task_budget_exceeded"),
        "projection_budget": ([*previous, {"role": "user", "content": "1. 概括记录。\n2. 查内部规范。"}],
                              "classifier_context_would_truncate"),
        "long_single_outside_support": ([{"role": "user", "content": "参考信息只供汇总。\n" * 40 + "概括这些背景。"}],
                                        "no_local_semantic_splitter"),
    }
    results = {}
    for name, (state, expected) in cases.items():
        status, reason, actions, timing = measure_action(agent, questions, policy, state, 8)
        if status != "unsupported" or reason != expected or actions or timing.get("forward_batches", 0):
            raise ValueError(f"Unsupported request was not rejected before inference: {name}")
        results[name] = {"reason": reason, "forward_batches": timing.get("forward_batches", 0)}
    return results


def api_smoke(agent, checkpoint, device, groups):
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from enterprise_router.serve import create_app

    def requests(client, states):
        bodies = []
        for state in states:
            response = client.post("/route", json={"state": state})
            response.raise_for_status()
            body = response.json()
            if body["external_rag_call_count"] or body["rag_dispatch_count"]:
                raise ValueError("API unexpectedly dispatched retrieval")
            bodies.append(body)
        return bodies

    supported = [*groups["short"], *groups["long_single"]]
    over_budget = groups["single_over_checkpoint"]
    with patch("enterprise_router.serve.load_agent", return_value=agent):
        with TestClient(create_app(checkpoint, device)) as client:
            legacy = requests(client, supported)
            legacy_over_budget = requests(client, over_budget)
        with TestClient(create_app(checkpoint, device, long_task=True)) as client:
            guarded = requests(client, supported)
            guarded_over_budget = requests(client, over_budget)
    if legacy != guarded:
        raise ValueError("A covered single-task response changed with the experimental flag")
    for old, guarded in zip(legacy_over_budget, guarded_over_budget, strict=True):
        trace = guarded.get("long_request", {})
        if (old["model_choice"] is None or guarded["action"] != "unsupported"
                or trace.get("reason") != "classifier_context_would_truncate"
                or not trace.get("timing", {}).get("truncated_rows") or trace["timing"]["forward_batches"]):
            raise ValueError("One-shot coverage guard differs across the experimental flag")
    return {"covered_singles_equal_across_flags": len(supported), "legacy_over_budget_scored": len(over_budget),
            "guarded_over_budget_rejected_before_forward": len(over_budget)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--requests-per-cell", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.requests_per_cell < 8 or args.requests_per_cell % 8:
        parser.error("Expected a new output and a positive workload in multiples of eight")
    torch.set_num_threads(2)

    began = time.perf_counter()
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    agent = load_agent(args.model, args.device)
    synchronize(args.device)
    ready = time.perf_counter()
    first = measure_action(agent, questions, policy, [{"role": "user", "content": SHORT_TEXTS[0]}], None)
    synchronize(args.device)
    first_complete = time.perf_counter()
    if first[0] != "one_shot":
        raise ValueError("First local request failed")

    groups = workload(agent.tok)
    unsupported = boundaries(agent, questions, policy)
    http = api_smoke(agent, args.model, args.device, groups)
    scenario_tokens = {name: [sum(len(agent.tok(turn["content"], add_special_tokens=False)["input_ids"]) for turn in row)
                              for row in scenarios] for name, scenarios in groups.items()}
    for scenarios in groups.values():
        for batch_size in MODES.values():
            measure_action(agent, questions, policy, scenarios[0], batch_size)
    schedule = [(name, mode, concurrency) for name in groups for mode in MODES for concurrency in (1, 4, 8)]
    random.Random(20261129).shuffle(schedule)
    results, signatures = {}, {}
    for name, mode, concurrency in schedule:
        key = f"{name}/{mode}/{concurrency}"
        metrics, signatures[key] = cell(agent, questions, policy, groups[name], MODES[mode], concurrency,
                                       args.requests_per_cell, args.device)
        if concurrency == 1 and mode == "L2_batch" and name in BUDGET_MS:
            metrics["serial_budget_ms"] = BUDGET_MS[name]
            all_scored = not metrics["statuses"].get("unsupported") and not metrics["requests_with_truncation_signal"]
            metrics["serial_budget_met_for_workload"] = all_scored and metrics["total_ms"]["p95"] <= BUDGET_MS[name]
        results[key] = metrics
    comparisons = {}
    concurrency_checks = {}
    for name in groups:
        for concurrency in (1, 4, 8):
            serial, batch = (signatures[f"{name}/{mode}/{concurrency}"] for mode in ("L1_serial", "L2_batch"))
            if set(serial) != set(batch):
                raise ValueError("L1 and L2 measured different scenarios")
            comparisons[f"{name}/{concurrency}"] = {"scenarios": len(serial),
                                                      "decision_mismatches": sum(serial[i] != batch[i] for i in serial)}
        for mode in MODES:
            reference = signatures[f"{name}/{mode}/1"]
            concurrency_checks[f"{name}/{mode}"] = {
                str(level): sum(reference[i] != signatures[f"{name}/{mode}/{level}"][i] for i in reference)
                for level in (4, 8)}
    cold = {"process_checkpoint_load_ms": (ready - began) * 1000,
            "first_local_classification_ms": (first_complete - ready) * 1000, "operating_system_cache_flushed": False}
    with (args.model / "model.safetensors").open("rb") as weight:
        model_sha = hashlib.file_digest(weight, "sha256").hexdigest()
    host = platform.processor()
    if platform.system() == "Darwin":
        host = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    report = {"scope": "synthetic in-process routing timings; no HTTP timing or downstream execution; separate HTTP smoke",
              "checkpoint_sha256": model_sha, "weight_directory": args.model.name, "host_cpu": host,
              "system": platform.system(), "device": str(agent.device), "precision": "fp32", "torch_threads": torch.get_num_threads(),
              "policy_version": policy.get("version"), "workload_sha256": digest(groups), "scenario_content_tokens": scenario_tokens,
              "startup": cold, "requests_per_cell": args.requests_per_cell, "cell_schedule_seed": 20261129,
              "routing": dict(sorted(results.items())), "serial_vs_batch": comparisons,
              "decisions_vs_serial_clients": concurrency_checks, "boundary_checks": unsupported,
              "api_smoke": http}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
