"""Measure frozen thesis candidates with explicit cold/warm/concurrency scopes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.runtime import LABELS, memory_stats, read_rows, synchronize
from enterprise_router.thesis_evidence import install_reserved_input_guard, refresh_manifest, replay_output, write_experiment


def synchronize_device(device):
    synchronize(device)


def summarize_performance(cold_load_seconds, first_seconds, warm_seconds, concurrency):
    if not warm_seconds or any(not math.isfinite(value) or value < 0 for value in warm_seconds):
        raise ValueError("Warm timing samples must be nonempty, finite and nonnegative")
    return {
        "cold_load_seconds": cold_load_seconds,
        "first_seconds": first_seconds,
        "warm": {
            "samples": len(warm_seconds),
            "p50_seconds": nearest_rank_percentile(warm_seconds, .5),
            "p95_seconds": nearest_rank_percentile(warm_seconds, .95),
            "throughput_per_second": len(warm_seconds) / sum(warm_seconds),
        },
        "concurrency": concurrency,
    }


def concurrency_summary(level, total_seconds, inside_seconds, wall_seconds):
    if level < 1 or not total_seconds or len(total_seconds) != len(inside_seconds):
        raise ValueError("Concurrency timing requires matching nonempty samples")
    if wall_seconds <= 0 or any(total < 0 or inside < 0 or inside > total
                               for total, inside in zip(total_seconds, inside_seconds, strict=True)):
        raise ValueError("Invalid concurrency timing or queue duration")
    queue = [total - inside for total, inside in zip(total_seconds, inside_seconds, strict=True)]
    return {
        "level": level,
        "requests": len(total_seconds),
        "wall_seconds": wall_seconds,
        "throughput_per_second": len(total_seconds) / wall_seconds,
        "total_p50_seconds": nearest_rank_percentile(total_seconds, .5),
        "total_p95_seconds": nearest_rank_percentile(total_seconds, .95),
        "inside_p95_seconds": nearest_rank_percentile(inside_seconds, .95),
        "queue_p95_seconds": nearest_rank_percentile(queue, .95),
    }


def raw_sample(request_id, total_seconds, inside_seconds, kind, round_number, synchronize=True, level=None):
    if total_seconds < 0 or inside_seconds < 0 or inside_seconds > total_seconds:
        raise ValueError("Invalid raw timing sample")
    if type(round_number) is not int or round_number < 1:
        raise ValueError("round_number must be a positive integer")
    return {
        "request_id": request_id,
        "kind": kind,
        "round": round_number,
        "total_seconds": total_seconds,
        "inside_seconds": inside_seconds,
        "queue_seconds": total_seconds - inside_seconds,
        "synchronize": synchronize,
        "level": level,
    }


def _measure_direct(checkpoint, rows, device, levels):
    from enterprise_router.runtime import load_agent, load_questions

    started = time.perf_counter()
    agent = load_agent(checkpoint, device)
    questions = load_questions(Path(checkpoint) / "schema.json")
    cold = time.perf_counter() - started
    lock = threading.Lock()

    def invoke(row):
        total_started = time.perf_counter()
        with lock:
            inside_started = time.perf_counter()
            answer = agent.system_one(row["state"], questions)["answers"]["rag_action"]
            synchronize_device(device)
            inside = time.perf_counter() - inside_started
        return time.perf_counter() - total_started, inside, answer["choice"]

    first, first_inside, _ = invoke(rows[0])
    invoke(rows[1])
    warm_results = [invoke(row) for row in rows[:16]]
    warm = [result[0] for result in warm_results]
    warm_samples = [raw_sample(row["id"], result[0], result[1], "warm", 1)
                    for row, result in zip(rows[:16], warm_results, strict=True)]
    concurrency = {}
    concurrency_samples = {}
    for level in levels:
        began = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as executor:
            results = list(executor.map(invoke, rows))
        wall = time.perf_counter() - began
        concurrency[str(level)] = concurrency_summary(
            level, [row[0] for row in results], [row[1] for row in results], wall)
        concurrency_samples[str(level)] = [raw_sample(row["id"], result[0], result[1], "concurrency", 1, level=level)
                                           for row, result in zip(rows, results, strict=True)]
    result = summarize_performance(cold, first, warm, concurrency)
    result.update({"device": str(agent.device), "precision": "fp32", **memory_stats(agent.device)})
    result["samples"] = {
        "cold": {"seconds": cold, "synchronize": False},
        "first": raw_sample(rows[0]["id"], first, first_inside, "first", 1),
        "warm": warm_samples,
        "concurrency": concurrency_samples,
    }
    del agent
    return result


def factorized_action(clear_logits, knowledge_logits):
    from enterprise_router.factorized import factorized_probabilities
    choice = factorized_probabilities(clear_logits, knowledge_logits).argmax(dim=-1).item()
    return LABELS[choice]


def _measure_factorized(checkpoint, rows, device, levels):
    import torch
    from enterprise_router.factorized import load_factorized_checkpoint
    from enterprise_router.runtime import collate, encode_rows, load_agent, load_questions
    from enterprise_router.train_factorized import raw_factorized_logits

    started = time.perf_counter()
    agent = load_agent("checkpoints/run-3", device)
    questions = load_questions("checkpoints/run-3/schema.json")
    model, _, _ = load_factorized_checkpoint(checkpoint, device)
    cold = time.perf_counter() - started
    lock = threading.Lock()

    def invoke(row):
        total_started = time.perf_counter()
        with lock:
            inside_started = time.perf_counter()
            item = encode_rows(agent, questions, [row], agent.cfg["max_len"], agent.cfg["head_max_len"])[0]
            clear, knowledge = raw_factorized_logits(model, agent, [item], 1)
            action = factorized_action(clear, knowledge)
            synchronize_device(device)
            inside = time.perf_counter() - inside_started
        return time.perf_counter() - total_started, inside, action

    first, first_inside, _ = invoke(rows[0])
    invoke(rows[1])
    warm_results = [invoke(row) for row in rows[:16]]
    warm = [result[0] for result in warm_results]
    warm_samples = [raw_sample(row["id"], result[0], result[1], "warm", 1)
                    for row, result in zip(rows[:16], warm_results, strict=True)]
    concurrency = {}
    concurrency_samples = {}
    for level in levels:
        began = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as executor:
            results = list(executor.map(invoke, rows))
        wall = time.perf_counter() - began
        concurrency[str(level)] = concurrency_summary(
            level, [row[0] for row in results], [row[1] for row in results], wall)
        concurrency_samples[str(level)] = [raw_sample(row["id"], result[0], result[1], "concurrency", 1, level=level)
                                           for row, result in zip(rows, results, strict=True)]
    result = summarize_performance(cold, first, warm, concurrency)
    result.update({"device": str(agent.device), "precision": "fp32", **memory_stats(agent.device)})
    result["samples"] = {
        "cold": {"seconds": cold, "synchronize": False},
        "first": raw_sample(rows[0]["id"], first, first_inside, "first", 1),
        "warm": warm_samples,
        "concurrency": concurrency_samples,
    }
    del agent, model
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data-v4")
    parser.add_argument("--model", action="append", required=True, help="name=checkpoint")
    parser.add_argument("--rag-result", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--levels", default="1,4,8")
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    blocked_inputs = install_reserved_input_guard()
    if args.limit < 2:
        parser.error("limit must be at least two")
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    levels = tuple(int(value) for value in args.levels.split(","))
    rows = read_rows(Path(args.data_dir) / "validation.jsonl", "validation")[:args.limit]
    results = {}
    for specification in args.model:
        name, separator, checkpoint = specification.partition("=")
        if not separator or not name or not checkpoint:
            raise ValueError("Each --model must be name=checkpoint")
        if (Path(checkpoint) / "router_config.json").is_file():
            result = _measure_factorized(checkpoint, rows, args.device, levels)
        else:
            result = _measure_direct(checkpoint, rows, args.device, levels)
        result["model_artifact_bytes"] = sum(path.stat().st_size for path in Path(checkpoint).glob("*.safetensors"))
        metadata_path = Path(checkpoint) / "training_metadata.json"
        result["trainable_parameters"] = (json.loads(metadata_path.read_text()).get("trainable_parameters")
                                          if metadata_path.is_file() else None)
        result["process_max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        recomputed_p95 = nearest_rank_percentile(
            [sample["total_seconds"] for sample in result["samples"]["warm"]], .95)
        if recomputed_p95 != result["warm"]["p95_seconds"]:
            raise RuntimeError("Raw warm samples do not reproduce aggregate P95")
        result["raw_p95_recheck"] = {"warm_p95_seconds": recomputed_p95, "status": "passed"}
        results[name] = result
        gc.collect()
    protocol = {"experiment": "PERFORMANCE", "device": args.device, "precision": "fp32",
                "data": "v4 validation only", "rows": len(rows), "levels": levels,
                "raw_samples": ["cold", "first", "warm", "concurrency"], "test_used": False}
    result = {"status": "completed", "models": results,
              "blocked_file_accesses": blocked_inputs, "test_used": False}
    if args.rag_result:
        rag = json.loads(args.rag_result.read_text())
        result["rag"] = {name: {key: arm["metrics"][key] for key in
                                ("routing_seconds_total", "retrieval_seconds_total", "retrieval_p95_ms",
                                 "render_p50_ms", "render_p95_ms")}
                         for name, arm in rag["arms"].items()}
    best = min(results, key=lambda name: results[name]["warm"]["p95_seconds"])
    conclusion = {
        "summary": f"统一性能测量完成；最低短请求热 P95 为 {best}={results[best]['warm']['p95_seconds']*1000:.2f} ms。",
        "evidence_scope": f"v4 validation {len(rows)} 条固定输入，{args.device} FP32；冷加载、首次、热态和并发分列。",
        "decision": "仅按相同输入和设备比较路由资源，不把结构不变或热缓存差异解释为微调加速。",
        "limitations": "小样本本机测量不包含完整企业生产流量；MPS allocated、driver 和 RSS 不可互换。",
    }
    command = (f"PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
               f"scripts/run_thesis_performance.py --data-dir {args.data_dir} --device {args.device} "
               f"--levels {args.levels} --limit {args.limit} --output {replay_output(output)} "
               + " ".join(f"--model {value}" for value in args.model)
               + (f" --rag-result {args.rag_result}" if args.rag_result else ""))
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    refresh_manifest(output)
    print(json.dumps({"output": str(output), "best_warm_p95_arm": best}))


if __name__ == "__main__":
    main()
