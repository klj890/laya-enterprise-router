"""Frozen vLLM capacity probe; no public quality requests are inferred here."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

from .public_benchmark_protocol import canonical, sha, strict_load
from .public_screen_runner import atomic_json, digest, model_identity, validate_model_identity, REVISIONS
from . import public_screen_v2_feasibility as v2


VERSION = "public-screen-v3-vllm-feasibility"
ROOT = Path(__file__).resolve().parents[2]
SMOKE = v2.SMOKE + ((4096, 3072, 90),)
GLOBAL_SECONDS = 180
ENGINE_VERSION = "0.30.0"
WEIGHT_NAMES = ("model.safetensors-00001-of-00002.safetensors",
                "model.safetensors-00002-of-00002.safetensors")
WEIGHT_SHA256 = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}


def weight_identity(model_path):
    snapshot = Path(model_path).resolve(strict=True)
    index = strict_load((snapshot / "model.safetensors.index.json").read_text())
    if set(index.get("weight_map", {}).values()) != set(WEIGHT_NAMES):
        raise ValueError("weight shard set drift")
    blobs = snapshot.parent.parent / "blobs"
    hashes = {}
    for name in WEIGHT_NAMES:
        source = snapshot / name
        target = source.resolve(strict=True)
        if (not source.is_symlink() or blobs.is_symlink()
                or not target.is_relative_to(blobs) or not target.is_file()):
            raise ValueError("unsafe weight shard")
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    if hashes != WEIGHT_SHA256:
        raise ValueError("weight bytes drift")
    return hashes


def code_hashes():
    names = ("src/enterprise_router/public_screen_v3_feasibility.py",
             "scripts/run_public_screen_v3_feasibility.py")
    return {**v2.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset):
    base = v2.specification(dataset)
    return {"version": VERSION, "candidate": "4b", "model_id": base["model_id"],
            "model_revision": base["model_revision"], "model_identity": base["model_identity"],
            "weight_sha256": WEIGHT_SHA256,
            "manifest_sha256": base["manifest_sha256"], "data_hashes": base["data_hashes"],
            "code_hashes": code_hashes(), "requests": base["requests"],
            "constraint_audit": base["constraint_audit"], "precision": "bfloat16",
            "engine": {"name": "vllm", "version": ENGINE_VERSION, "tensor_parallel_size": 1,
                       "max_model_len": 8192, "max_num_seqs": 1,
                       "gpu_memory_utilization": 0.80, "enable_prefix_caching": False,
                       "enforce_eager": True, "trust_remote_code": False,
                       "language_model_only": True, "generation_config": "vllm",
                       "seed": 20260930, "batch_size": 1, "concurrency": 1,
                       "numeric_guard_scope": "engine errors, returned token IDs and exact length; not full-logits finite scan"},
            "generation": {"temperature": 0.0, "n": 1, "ignore_eos": True,
                           "min_tokens_equals_max_tokens": True, "detokenize": False,
                           "watermarking": False, "top_p": 1.0, "top_k": 0,
                           "presence_penalty": 0.0, "frequency_penalty": 0.0,
                           "repetition_penalty": 1.0, "synthetic_token_ids_only": True},
            "smoke": [{"index": i, "warmup": i == 0, "input_tokens": a,
                       "output_tokens": b, "deadline_seconds": c}
                      for i, (a, b, c) in enumerate(SMOKE)],
            "budget": {"global_seconds": GLOBAL_SECONDS, "benchmark_seconds": 900,
                       "request_max_seconds": 300, "cleanup_reserve_seconds": 30,
                       "retry_count": 0},
            "quality_execution": False, "paid_api_calls": 0}


def validate_plan(plan, dataset):
    if plan != specification(dataset):
        raise ValueError("frozen v3 feasibility plan drift")


def budget_gate(plan, measurements, spent):
    if len(measurements) != len(SMOKE):
        raise ValueError("incomplete probe")
    rates = [row["output_tokens"] / row["wall_seconds"] for row in measurements[1:]]
    rate = min(rates)
    schedule = [{**row, "deadline_seconds": v2.deadline(row["max_new_tokens"], rate)}
                for row in plan["requests"]]
    predicted = spent + sum(1.5 * row["max_new_tokens"] / rate + 1 for row in schedule) + 30
    ready = predicted <= 900 and all(row["deadline_seconds"] <= 300 for row in schedule)
    return {"r_safe_wall_tokens_per_second": rate, "deadline_schedule": schedule,
            "predicted_model_seconds": predicted, "execution_ready": ready,
            "budget_gate": "passed" if ready else "optimized_infeasible",
            "benchmark_actual_hard_cap_seconds": 900,
            "prediction_guarantees_completion": False}


def validate_measurement(row, index):
    a, b, limit = SMOKE[index]
    if (type(row.get("index")) is not int or row["index"] != index
            or row.get("status") != "succeeded" or row.get("input_tokens") != a
            or row.get("output_tokens") != b or row.get("finish_reason") != "length"):
        raise ValueError("invalid v3 smoke shape/status")
    wall = row.get("wall_seconds")
    if type(wall) not in (int, float) or not math.isfinite(wall) or not 0 < wall <= limit:
        raise ValueError("invalid v3 smoke timing")


def _worker(connection, model_path, dataset):
    try:
        os.setsid()
        connection.send(("group_ready", None))
        import platform
        import torch
        import transformers
        import vllm
        from transformers import AutoTokenizer
        from .public_benchmark_protocol import read_rows
        from vllm import LLM, SamplingParams
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        audits = v2.audit_constraints(dataset, tokenizer)
        for row in read_rows(Path(dataset) / "requests.jsonl"):
            ids = tokenizer.apply_chat_template(row["state"], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False)
            if len(ids) > 4096:
                raise ValueError("input budget exceeded")
        tokenizer_seconds = time.perf_counter() - started
        load_started = time.perf_counter()
        llm = LLM(model=model_path, dtype="bfloat16", tensor_parallel_size=1,
                  max_model_len=8192, max_num_seqs=1, gpu_memory_utilization=0.80,
                  enable_prefix_caching=False, enforce_eager=True,
                  trust_remote_code=False, seed=20260930,
                  language_model_only=True, generation_config="vllm")
        load_seconds = time.perf_counter() - load_started
        connection.send(("loaded", {"python": platform.python_version(),
                                    "torch": str(torch.__version__),
                                    "transformers": str(transformers.__version__),
                                    "vllm": str(vllm.__version__), "cuda": str(torch.version.cuda),
                                    "device": torch.cuda.get_device_name(0),
                                    "precision": "bfloat16", "tokenizer_seconds": tokenizer_seconds,
                                    "model_load_seconds": load_seconds,
                                    "load_seconds": time.perf_counter() - started,
                                    "constraint_audit": audits}))
        special = set(tokenizer.all_special_ids)
        token = next(i for i in range(tokenizer.vocab_size) if i not in special)
        model_config = json.loads((Path(model_path) / "config.json").read_text())
        vocab_size = model_config.get("text_config", model_config).get("vocab_size")
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("invalid model vocabulary")
        for index, (n_input, n_output, _) in enumerate(SMOKE):
            connection.send(("start", index))
            begun = time.perf_counter()
            params = SamplingParams(temperature=0.0, n=1, max_tokens=n_output,
                                    min_tokens=n_output, ignore_eos=True,
                                    detokenize=False, seed=20260930,
                                    watermarking=False, top_p=1.0, top_k=0,
                                    presence_penalty=0.0, frequency_penalty=0.0,
                                    repetition_penalty=1.0)
            result = llm.generate({"prompt_token_ids": [token] * n_input},
                                  sampling_params=params, use_tqdm=False)
            wall = time.perf_counter() - begun
            if len(result) != 1 or len(result[0].outputs) != 1:
                raise ValueError("unexpected vLLM output count")
            output = result[0].outputs[0]
            ids = list(output.token_ids)
            if (len(ids) != n_output
                    or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)):
                raise ValueError("invalid generated tokens")
            connection.send(("measurement", {"index": index, "status": "succeeded",
                                             "input_tokens": n_input, "output_tokens": len(ids),
                                             "finish_reason": str(output.finish_reason),
                                             "wall_seconds": wall}))
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", {"type": type(exc).__name__, "message": str(exc)[:300]}))
    finally:
        connection.close()


def execute(dataset, plan_path, model_path, output, *, context=None, clock=time.perf_counter):
    started = clock()
    dataset, plan_path, model_path, output = map(Path, (dataset, plan_path, model_path, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, dataset)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("plan serialization drift")
    identity = model_identity(model_path, REVISIONS["4b"])
    validate_model_identity(identity, "4b")
    weight_hashes = weight_identity(model_path)
    if output.exists():
        raise ValueError("output already exists")
    output.mkdir(parents=True)
    result = {"version": VERSION, "status": "running", "execution_ready": False,
              "measurements": [], "runtime": None, "plan_sha256": digest(plan),
              "plan_file_sha256": sha(plan_path), "model_identity": identity,
              "weight_sha256": weight_hashes,
              "quality_execution": False, "paid_api_calls": 0}
    atomic_json(output / "plan.json", plan)
    atomic_json(output / "feasibility.json", result)
    context = context or mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(child, str(model_path.resolve()), str(dataset.resolve())))
    request_started, current, group_ready = None, None, False
    try:
        if clock() - started >= GLOBAL_SECONDS:
            result["status"] = "stopped_timeout"
            return result
        process.start()
        child.close()
        while True:
            remaining = GLOBAL_SECONDS - (clock() - started)
            if current is not None:
                remaining = min(remaining, SMOKE[current][2] - (clock() - request_started))
            if remaining <= 0 or not parent.poll(max(0, remaining)):
                result["status"] = "stopped_timeout"
                break
            try:
                kind, payload = parent.recv()
            except EOFError:
                kind, payload = "error", {"type": "WorkerExited", "message": "pipe closed"}
            if kind == "group_ready" and not group_ready:
                group_ready = True
            elif kind == "loaded" and group_ready and result["runtime"] is None:
                if (not isinstance(payload, dict) or payload.get("vllm") != ENGINE_VERSION
                        or payload.get("precision") != "bfloat16" or
                        any(not isinstance(payload.get(k), str) or not payload[k] for k in
                            ("python", "torch", "transformers", "cuda", "device"))):
                    raise ValueError("runtime identity drift")
                v2.validate_runtime({k: v for k, v in payload.items() if k != "vllm"},
                                    {"constraint_audit": plan["constraint_audit"]})
                result["runtime"] = payload
            elif kind == "start" and result["runtime"] is not None and current is None and payload == len(result["measurements"]):
                current, request_started = payload, clock()
            elif kind == "measurement" and current is not None:
                validate_measurement(payload, current)
                if clock() - request_started > SMOKE[current][2]:
                    raise ValueError("probe deadline exceeded")
                result["measurements"].append(payload)
                current = None
            elif kind == "done" and current is None and len(result["measurements"]) == len(SMOKE):
                if clock() - started > GLOBAL_SECONDS:
                    raise ValueError("global smoke deadline exceeded")
                result["status"] = "completed"
                result.update(budget_gate(plan, result["measurements"], clock() - started))
                break
            elif kind == "error":
                result["status"], result["error"] = "stopped_execution_error", payload
                break
            else:
                raise ValueError("worker protocol drift")
            atomic_json(output / "feasibility.json", result)
    except Exception as exc:
        result["status"], result["error"] = "stopped_execution_error", {"type": type(exc).__name__, "message": str(exc)[:300]}
    finally:
        if process.pid is not None:
            if group_ready:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            elif process.is_alive():
                process.terminate()
        if process.pid is not None:
            process.join(timeout=5)
            if group_ready:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            elif process.is_alive():
                process.kill()
            if process.is_alive():
                process.join(timeout=5)
        child.close()
        parent.close()
        result["wall_seconds"] = clock() - started
        atomic_json(output / "feasibility.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze_plan:
        if args.plan.exists():
            raise ValueError("plan already exists")
        plan = specification(args.dataset)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, plan)
        result = plan
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires model-path and output")
        result = execute(args.dataset, args.plan, args.model_path, args.output)
    print(canonical(result))
