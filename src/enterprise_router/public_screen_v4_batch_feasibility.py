"""Frozen batch-eight vLLM capacity probe; never generates public answers."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
import time

from . import public_screen_v2_feasibility as v2
from . import public_screen_v3_feasibility as v3
from .public_benchmark_protocol import canonical, read_rows, sha, strict_load
from .public_screen_runner import (REVISIONS, atomic_json, digest, model_identity,
                                   validate_model_identity)


VERSION = "public-screen-v4-batch8-feasibility"
ROOT = Path(__file__).resolve().parents[2]
BATCH_SIZE = 8
PROBES = ((64, 64, 30), (4096, 256, 45), (4096, 1024, 90))
GLOBAL_SECONDS = 180


def groups(requests: list[dict]) -> list[dict]:
    """Stable worst-cap-first groups with original indices retained."""
    ordered = sorted(requests, key=lambda row: (-row["max_new_tokens"], row["sequence_index"]))
    return [{"index": i // BATCH_SIZE,
             "sequence_indices": [row["sequence_index"] for row in ordered[i:i + BATCH_SIZE]],
             "max_new_tokens": max(row["max_new_tokens"] for row in ordered[i:i + BATCH_SIZE])}
            for i in range(0, len(ordered), BATCH_SIZE)]


def code_hashes() -> dict[str, str]:
    names = ("src/enterprise_router/public_screen_v4_batch_feasibility.py",
             "scripts/run_public_screen_v4_batch_feasibility.py")
    return {**v3.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset: Path) -> dict:
    base = v3.specification(dataset)
    requests = base["requests"]
    grouped = groups(requests)
    if len(requests) != 120 or len(grouped) != 15 or sum(g["max_new_tokens"] for g in grouped) != 9728:
        raise ValueError("frozen batch capacity drift")
    base.update({
        "version": VERSION, "code_hashes": code_hashes(),
        "groups": grouped, "total_group_max_tokens": 9728,
        "engine": {**base["engine"], "max_num_seqs": BATCH_SIZE,
                   "batch_size": BATCH_SIZE, "concurrency": BATCH_SIZE,
                   "sampler": "native", "VLLM_USE_FLASHINFER_SAMPLER": "0",
                   "CUDA_HOME": "unset", "PATH_requires": "venv/bin/ninja"},
        "smoke": [{"index": i, "warmup": i == 0, "batch_size": BATCH_SIZE,
                   "input_tokens_per_sequence": n_input,
                   "output_tokens_per_sequence": n_output, "deadline_seconds": deadline}
                  for i, (n_input, n_output, deadline) in enumerate(PROBES)],
        "budget": {**base["budget"], "global_seconds": GLOBAL_SECONDS,
                   "request_max_seconds": 300},
        "gate_formula": {
            "safe_rate": "min(256/t256,1024/t1024) per sequence",
            "early_reject": "spent+1.5*9728/r256+15+30+90>900",
            "predicted_seconds": "spent+1.5*9728/r_safe+15+30",
            "watchdog_seconds": "max(30,ceil(5+2*3072/r_safe))<=300",
            "retry_count": 0},
    })
    return base


def validate_plan(plan: dict, dataset: Path) -> None:
    if plan != specification(dataset):
        raise ValueError("frozen v4 batch feasibility plan drift")


def validate_measurement(row: dict, index: int) -> None:
    n_input, n_output, deadline = PROBES[index]
    if (type(row.get("index")) is not int or row["index"] != index
            or row.get("status") != "succeeded"
            or row.get("batch_size") != BATCH_SIZE
            or row.get("input_tokens_per_sequence") != n_input
            or row.get("output_tokens_per_sequence") != n_output
            or row.get("finish_reasons") != ["length"] * BATCH_SIZE):
        raise ValueError("invalid batch probe shape/status")
    wall = row.get("wall_seconds")
    if type(wall) not in (int, float) or not math.isfinite(wall) or not 0 < wall <= deadline:
        raise ValueError("invalid batch probe timing")


def budget_gate(measurements: list[dict], spent: float, *, early: bool = False) -> dict:
    required = 2 if early else len(PROBES)
    if len(measurements) != required or not math.isfinite(spent) or spent < 0:
        raise ValueError("incomplete batch probe")
    rates = [PROBES[i][1] / measurements[i]["wall_seconds"] for i in range(1, required)]
    rate = min(rates)
    predicted = spent + 1.5 * 9728 / rate + 15 + 30 + (90 if early else 0)
    watchdog = max(30, math.ceil(5 + 2 * 3072 / rate))
    return {"r_safe_wall_tokens_per_second_per_sequence": rate,
            "predicted_model_seconds": predicted, "max_watchdog_seconds": watchdog,
            "execution_ready": not early and predicted <= 900 and watchdog <= 300,
            "budget_gate": ("early_optimized_infeasible" if early else
                            "passed" if predicted <= 900 and watchdog <= 300 else "optimized_infeasible"),
            "benchmark_actual_hard_cap_seconds": 900,
            "prediction_guarantees_completion": False}


def _worker(connection, model_path: str, dataset: str) -> None:
    try:
        os.setsid()
        connection.send(("group_ready", None))
        if os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") != "0":
            raise ValueError("native sampler environment drift")
        if os.environ.get("CUDA_HOME") is not None or shutil.which("ninja") is None:
            raise ValueError("CUDA_HOME/PATH environment drift")
        import platform
        import torch
        import transformers
        import vllm
        from transformers import AutoTokenizer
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
                  max_model_len=8192, max_num_seqs=BATCH_SIZE, gpu_memory_utilization=0.80,
                  enable_prefix_caching=False, enforce_eager=True,
                  trust_remote_code=False, seed=20260930,
                  language_model_only=True, generation_config="vllm")
        load_seconds = time.perf_counter() - load_started
        connection.send(("loaded", {"python": platform.python_version(),
                                    "torch": str(torch.__version__),
                                    "transformers": str(transformers.__version__),
                                    "vllm": str(vllm.__version__), "cuda": str(torch.version.cuda),
                                    "device": torch.cuda.get_device_name(0), "precision": "bfloat16",
                                    "sampler_environment": os.environ["VLLM_USE_FLASHINFER_SAMPLER"],
                                    "tokenizer_seconds": tokenizer_seconds,
                                    "model_load_seconds": load_seconds,
                                    "load_seconds": time.perf_counter() - started,
                                    "constraint_audit": audits}))
        special = set(tokenizer.all_special_ids)
        token = next(i for i in range(tokenizer.vocab_size) if i not in special)
        model_config = json.loads((Path(model_path) / "config.json").read_text())
        vocab_size = model_config.get("text_config", model_config).get("vocab_size")
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("invalid model vocabulary")
        for index, (n_input, n_output, _) in enumerate(PROBES):
            connection.send(("start", index))
            begun = time.perf_counter()
            params = SamplingParams(temperature=0.0, n=1, max_tokens=n_output,
                                    min_tokens=n_output, ignore_eos=True, detokenize=False,
                                    seed=20260930, watermarking=False, top_p=1.0, top_k=0,
                                    presence_penalty=0.0, frequency_penalty=0.0,
                                    repetition_penalty=1.0)
            prompts = [{"prompt_token_ids": [token] * n_input} for _ in range(BATCH_SIZE)]
            result = llm.generate(prompts, sampling_params=params, use_tqdm=False)
            wall = time.perf_counter() - begun
            if len(result) != BATCH_SIZE or any(len(request.outputs) != 1 for request in result):
                raise ValueError("unexpected vLLM batch output count")
            outputs = [request.outputs[0] for request in result]
            for output in outputs:
                ids = list(output.token_ids)
                if (len(ids) != n_output or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)):
                    raise ValueError("invalid generated tokens")
            connection.send(("measurement", {"index": index, "status": "succeeded",
                                             "batch_size": BATCH_SIZE,
                                             "input_tokens_per_sequence": n_input,
                                             "output_tokens_per_sequence": n_output,
                                             "finish_reasons": [str(out.finish_reason) for out in outputs],
                                             "wall_seconds": wall}))
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", {"type": type(exc).__name__, "message": str(exc)[:300]}))
    finally:
        connection.close()


def execute(dataset, plan_path, model_path, output, *, context=None, clock=time.perf_counter) -> dict:
    started = clock()
    dataset, plan_path, model_path, output = map(Path, (dataset, plan_path, model_path, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, dataset)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("plan serialization drift")
    identity = model_identity(model_path, REVISIONS["4b"])
    validate_model_identity(identity, "4b")
    weight_hashes = v3.weight_identity(model_path)
    if output.exists():
        raise ValueError("output already exists")
    output.mkdir(parents=True)
    result = {"version": VERSION, "status": "running", "execution_ready": False,
              "measurements": [], "runtime": None, "plan_sha256": digest(plan),
              "plan_file_sha256": sha(plan_path), "model_identity": identity,
              "weight_sha256": weight_hashes, "quality_execution": False, "paid_api_calls": 0}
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
                remaining = min(remaining, PROBES[current][2] - (clock() - request_started))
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
                if (not isinstance(payload, dict) or payload.get("vllm") != v3.ENGINE_VERSION
                        or payload.get("precision") != "bfloat16"
                        or payload.get("sampler_environment") != "0"):
                    raise ValueError("runtime identity drift")
                v2.validate_runtime({k: v for k, v in payload.items() if k not in ("vllm", "sampler_environment")},
                                    {"constraint_audit": plan["constraint_audit"]})
                result["runtime"] = payload
            elif kind == "start" and result["runtime"] is not None and current is None and payload == len(result["measurements"]):
                current, request_started = payload, clock()
            elif kind == "measurement" and current is not None:
                validate_measurement(payload, current)
                if clock() - request_started > PROBES[current][2]:
                    raise ValueError("probe deadline exceeded")
                result["measurements"].append(payload)
                current = None
                if len(result["measurements"]) == 2:
                    early = budget_gate(result["measurements"], clock() - started, early=True)
                    if early["predicted_model_seconds"] > 900:
                        result.update(early)
                        result["status"] = "stopped_early_infeasible"
                        break
            elif kind == "done" and current is None and len(result["measurements"]) == len(PROBES):
                if clock() - started > GLOBAL_SECONDS:
                    raise ValueError("global probe deadline exceeded")
                result["status"] = "completed"
                result.update(budget_gate(result["measurements"], clock() - started))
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


def main() -> None:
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
