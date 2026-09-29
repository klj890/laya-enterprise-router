"""Run the phase-0 host-context MPS performance pilot without semantic test data."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import resource
import time

from enterprise_router.protocol import ceil_to_five, nearest_rank_percentile
from enterprise_router.runtime import (apply_policy, encode_rows, load_agent, load_questions,
                                       memory_stats, probabilities, raw_logits)


ROOT = Path(__file__).resolve().parents[1]
TASK_COUNTS = (2, 4, 8)
TOKEN_BUCKETS = (512, 1024, 4096)


def token_count(agent, text):
    return len(agent.tok(text, add_special_tokens=False)["input_ids"])


def build_request(agent, task_count, target_tokens, variant):
    tasks = [f"[TASK-{index + 1}] 用给定数字 {variant + index + 2} 和 {index + 3} 做通用加法并说明结果。"
             for index in range(task_count)]
    prefix = "\n".join(tasks) + "\n[BACKGROUND] 以下是已提供的虚构背景材料，不包含企业规则："
    low, high = 0, 1
    while token_count(agent, prefix + ("甲" * high)) < target_tokens:
        low, high = high, high * 2
    while low < high:
        middle = (low + high) // 2
        candidate = prefix + ("甲" * middle)
        if token_count(agent, candidate) < target_tokens:
            low = middle + 1
        else:
            high = middle
    text = prefix + ("甲" * low)
    return {"id": f"pilot-{target_tokens}-{task_count}-{variant:02d}",
            "task_count": task_count, "target_tokens": target_tokens,
            "actual_tokens": token_count(agent, text), "text": text,
            "source_family": "phase0-performance-only-excluded-from-data-v3"}


def split_tasks(request):
    return [line.split("] ", 1)[1] for line in request.splitlines() if line.startswith("[TASK-")]


def rss_mb():
    # macOS ru_maxrss is bytes; Linux is KiB. This project records the host platform.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024)


def measure_request(agent, questions, policy, request, batch_size):
    began = time.perf_counter()
    _ = token_count(agent, request["text"])
    tasks = split_tasks(request["text"])
    preprocessed = time.perf_counter()
    rows = [{"id": f"{request['id']}-task-{index}", "group_id": request["id"],
             "split": "performance", "label": "skip",
             "state": [{"role": "user", "content": task}]}
            for index, task in enumerate(tasks)]
    items = encode_rows(agent, questions, rows, 256, 128)
    encoded = time.perf_counter()
    logits, _ = raw_logits(agent, items, batch_size)
    probs = probabilities(logits, 1.0)
    actions = [apply_policy(row.tolist(), policy) for row in probs]
    finished = time.perf_counter()
    lengths = [len(item["ids"]) for item in items]
    padded = 0
    for start in range(0, len(lengths), batch_size):
        chunk = lengths[start:start + batch_size]
        padded += max(chunk) * len(chunk)
    return {"total_ms": (finished - began) * 1000,
            "preprocess_ms": (preprocessed - began) * 1000,
            "encode_ms": (encoded - preprocessed) * 1000,
            "forward_decode_policy_ms": (finished - encoded) * 1000,
            "encoded_rows": len(items), "encoded_tokens": sum(lengths),
            "padded_tokens": padded, "actions": actions,
            "truncated_rows": sum(item["state_truncated"] for item in items)}


def summary(values):
    return {"n": len(values), "p50_ms": nearest_rank_percentile(values, .50),
            "p95_ms": nearest_rank_percentile(values, .95),
            "minimum_ms": min(values), "maximum_ms": max(values)}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def finalize_result(result):
    budgets = {}
    for task_count in TASK_COUNTS:
        cells = [row for row in result["cells"] if row["task_count"] == task_count]
        measured = max(row["worst_round_p95_ms"] for row in cells)
        preprocessing = max(row["worst_preprocess_p95_ms"] for row in cells)
        measured_margin = ceil_to_five(1.25 * measured)
        serial_upper = ceil_to_five(60 * task_count + preprocessing)
        budgets[f"long_{task_count}_task_p95_ms"] = max(measured_margin, serial_upper)
        result.setdefault("measured_compute_baseline", {})[str(task_count)] = {
            "worst_p95_ms": measured, "preprocess_p95_ms": preprocessing,
            "one_point_two_five_margin_ms": measured_margin,
            "serial_upper_ms": serial_upper}
    result["frozen_budgets_ms"] = budgets
    result["budget_rule"] = "max(ceil_to_5(1.25 * worst measured P95), ceil_to_5(60ms * task_count + worst structural preprocessing P95))"
    result["limitations"] = ["given gold structural task spans; not semantic splitting evidence",
                             "no retrieval, generation, HTTP, or external API",
                             "classifier input remains max_len=256/head_max_len=128"]
    result["status"] = "complete"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="checkpoints/final")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--measure", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--variants", type=int, default=10)
    parser.add_argument("--output", default="reports/phase0-performance.json")
    parser.add_argument("--pilot-output", default="reports/perf-v3-pilot.json")
    parser.add_argument("--finalize-existing", action="store_true")
    parser.add_argument("--cold-only", action="store_true")
    parser.add_argument("--cold-runs", type=int, default=3)
    args = parser.parse_args(argv)
    if args.finalize_existing:
        output = ROOT / args.output
        result = finalize_result(json.loads(output.read_text(encoding="utf-8")))
        write_json(output, result)
        print(json.dumps({"status": result["status"], "output": str(output),
                          "frozen_budgets_ms": result["frozen_budgets_ms"]}), flush=True)
        return
    if args.cold_only:
        import torch
        output = ROOT / args.output
        result = json.loads(output.read_text(encoding="utf-8"))
        times = []
        for _ in range(args.cold_runs):
            began = time.perf_counter()
            cold_agent = load_agent(ROOT / args.model, args.device)
            if str(cold_agent.device) != args.device:
                raise RuntimeError("cold load used unexpected device")
            times.append((time.perf_counter() - began) * 1000)
            del cold_agent
            gc.collect()
            if args.device == "mps":
                torch.mps.empty_cache()
        result["cold_load"] = {"runs": args.cold_runs, "times_ms": times,
                               "summary": summary(times), "scope": "checkpoint load only; first request excluded"}
        write_json(output, result)
        print(json.dumps(result["cold_load"]), flush=True)
        return
    if min(args.warmup, args.measure, args.rounds, args.variants) < 1:
        parser.error("warmup/measure/rounds/variants must be positive")

    agent = load_agent(ROOT / args.model, args.device)
    questions = load_questions(ROOT / "schema.json")
    policy = json.loads((ROOT / args.model / "policy.json").resolve().read_text())
    pilot = [build_request(agent, tasks, tokens, variant)
             for tokens in TOKEN_BUCKETS for tasks in TASK_COUNTS for variant in range(args.variants)]
    pilot_digest = hashlib.sha256("".join(row["text"] for row in pilot).encode()).hexdigest()
    write_json(ROOT / args.pilot_output, {"scope": "performance only; permanently excluded from data-v3",
               "sha256": pilot_digest, "requests": pilot})

    result = {"status": "running", "device": str(agent.device), "precision": "fp32",
              "model": str((ROOT / args.model).resolve()), "warmup_per_cell": args.warmup,
              "measure_per_round": args.measure, "rounds": args.rounds,
              "variants_per_cell": args.variants, "pilot_sha256": pilot_digest, "cells": []}
    output = ROOT / args.output
    for tokens in TOKEN_BUCKETS:
        for task_count in TASK_COUNTS:
            requests = [row for row in pilot if row["target_tokens"] == tokens and row["task_count"] == task_count]
            for batch_size in (value for value in (1, 2, 4, 8) if value <= task_count):
                for index in range(args.warmup):
                    measure_request(agent, questions, policy, requests[index % len(requests)], batch_size)
                rounds = []
                for round_no in range(args.rounds):
                    measurements = [measure_request(agent, questions, policy,
                                    requests[(index + round_no) % len(requests)], batch_size)
                                    for index in range(args.measure)]
                    rounds.append({"round": round_no + 1,
                                   "total": summary([row["total_ms"] for row in measurements]),
                                   "preprocess": summary([row["preprocess_ms"] for row in measurements]),
                                   "encode": summary([row["encode_ms"] for row in measurements]),
                                   "forward_decode_policy": summary([row["forward_decode_policy_ms"] for row in measurements])})
                cell = {"target_request_tokens": tokens, "actual_token_range": [min(row["actual_tokens"] for row in requests),
                         max(row["actual_tokens"] for row in requests)], "task_count": task_count,
                        "batch_size": batch_size, "encoded_rows": task_count,
                        "rounds": rounds, "worst_round_p95_ms": max(row["total"]["p95_ms"] for row in rounds),
                        "worst_preprocess_p95_ms": max(row["preprocess"]["p95_ms"] for row in rounds),
                        **memory_stats(agent.device), "rss_max_mb": rss_mb()}
                result["cells"].append(cell)
                write_json(output, result)
                print(json.dumps({key: cell[key] for key in ("target_request_tokens", "task_count", "batch_size", "worst_round_p95_ms")}), flush=True)

    result = finalize_result(result)
    write_json(output, result)
    print(json.dumps({"status": result["status"], "output": str(output),
                      "frozen_budgets_ms": result["frozen_budgets_ms"]}), flush=True)


if __name__ == "__main__":
    main()
