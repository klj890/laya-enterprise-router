"""Frozen 4B batch-eight public development screen; no training or paid API calls."""
from __future__ import annotations

import argparse
import hashlib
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
from . import public_screen_v4_batch_feasibility as v4
from .public_benchmark_protocol import canonical, read_rows, sha, strict_load
from .public_screen_runner import (REVISIONS, atomic_json, audit_data, digest,
                                   expansion_gate, model_identity, score_response,
                                   validate_model_identity)


VERSION = "public-screen-v4-batch8-4b-quality"
ROOT = Path(__file__).resolve().parents[2]
GLOBAL_SECONDS = 900
PREREQUISITE_FILE_SHA256 = "cd74a10a1c76a4034e2012115b7cc61e363e378c4f752f1632abc8651732c882"


def prerequisite(directory: Path, dataset: Path) -> tuple[dict, dict[str, str]]:
    directory = Path(directory)
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != {"feasibility.json", "plan.json"}:
        raise ValueError("missing or extra feasibility evidence")
    if any(p.is_symlink() for p in directory.iterdir()):
        raise ValueError("symlink feasibility evidence")
    saved = strict_load((directory / "plan.json").read_text())
    v4.validate_plan(saved, dataset)
    run = strict_load((directory / "feasibility.json").read_text())
    if (sha(directory / "plan.json") != PREREQUISITE_FILE_SHA256
            or run.get("plan_sha256") != digest(saved)
            or run.get("plan_file_sha256") != PREREQUISITE_FILE_SHA256
            or run.get("status") != "completed" or run.get("execution_ready") is not True
            or run.get("quality_execution") is not False or run.get("paid_api_calls") != 0
            or run.get("model_identity") != saved["model_identity"]
            or run.get("budget_gate") != "passed"
            or len(run.get("measurements", [])) != 3):
        raise ValueError("feasibility evidence drift or incomplete")
    for index, row in enumerate(run["measurements"]):
        v4.validate_measurement(row, index)
    gate = v4.budget_gate(run["measurements"], run.get("wall_seconds", float("nan")))
    if (not math.isclose(run.get("r_safe_wall_tokens_per_second_per_sequence", float("nan")),
                         gate["r_safe_wall_tokens_per_second_per_sequence"], rel_tol=1e-9)
            or run.get("max_watchdog_seconds") != gate["max_watchdog_seconds"]
            or type(run.get("predicted_model_seconds")) not in (int, float)
            or not math.isfinite(run["predicted_model_seconds"])
            or not 0 <= gate["predicted_model_seconds"] - run["predicted_model_seconds"] <= 10):
        raise ValueError("feasibility gate drift")
    v2.validate_runtime({k: value for k, value in run["runtime"].items()
                         if k not in ("vllm", "sampler_environment")},
                        {"constraint_audit": saved["constraint_audit"]})
    if (run["runtime"].get("vllm") != v3.ENGINE_VERSION
            or run["runtime"].get("sampler_environment") != "0"
            or run.get("weight_sha256") != v3.WEIGHT_SHA256):
        raise ValueError("feasibility engine/weight drift")
    return run, {name: sha(directory / name) for name in ("plan.json", "feasibility.json")}


def group_deadline(cap: int, rate: float) -> int:
    if type(cap) is not int or cap <= 0 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid batch schedule")
    return max(30, math.ceil(5 + 2 * cap / rate))


def code_hashes() -> dict[str, str]:
    names = ("src/enterprise_router/public_screen_v4_batch_quality.py",
             "scripts/run_public_screen_v4_batch_quality.py")
    return {**v4.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset: Path, evidence: Path) -> dict:
    audit_data(dataset)
    prior, evidence_hashes = prerequisite(evidence, dataset)
    feasibility = v4.specification(dataset)
    rate = prior["r_safe_wall_tokens_per_second_per_sequence"]
    schedule = [{**group, "deadline_seconds": group_deadline(group["max_new_tokens"], rate)}
                for group in feasibility["groups"]]
    if len(schedule) != 15 or max(g["deadline_seconds"] for g in schedule) > 300:
        raise ValueError("batch schedule exceeds watchdog")
    return {"version": VERSION, "candidate": "4b", "split": "screening_dev",
            "request_count": 120, "model_id": feasibility["model_id"],
            "model_revision": feasibility["model_revision"],
            "model_identity": feasibility["model_identity"],
            "weight_sha256": feasibility["weight_sha256"],
            "manifest_sha256": feasibility["manifest_sha256"],
            "data_hashes": feasibility["data_hashes"], "code_hashes": code_hashes(),
            "prerequisite_evidence_hashes": evidence_hashes,
            "prerequisite_plan_file_sha256": PREREQUISITE_FILE_SHA256,
            "r_safe_wall_tokens_per_second_per_sequence": rate,
            "groups": schedule, "requests": feasibility["requests"],
            "precision": "bfloat16",
            "engine": {**feasibility["engine"], "batch_size": 8, "max_num_seqs": 8},
            "generation": {"temperature": 0.0, "n": 1, "top_p": 1.0,
                           "top_k": 0, "presence_penalty": 0.0,
                           "frequency_penalty": 0.0, "repetition_penalty": 1.0,
                           "ignore_eos": False, "min_tokens": 0,
                           "enable_thinking": False, "detokenize": False,
                           "watermarking": False, "seed": 20260930,
                           "max_input_tokens": 4096,
                           "max_new_tokens_per_request": "frozen v4 requests"},
            "budget": {"global_seconds_including_preflight_and_load": GLOBAL_SECONDS,
                       "group_deadline_formula": "max(30,ceil(5+2*group_cap/r_safe))",
                       "group_max_seconds": 300, "retry_count": 0},
            "quality_execution": True, "economic_evaluable": False,
            "paid_api_calls": 0}


def validate_plan(plan: dict, dataset: Path, evidence: Path) -> None:
    if plan != specification(dataset, evidence):
        raise ValueError("frozen quality plan drift")


def _worker(connection, model_path: str, dataset: str, plan: dict) -> None:
    try:
        os.setsid()
        connection.send(("group_ready", None))
        if (os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") != "0"
                or os.environ.get("CUDA_HOME") is not None or shutil.which("ninja") is None):
            raise ValueError("native sampler CUDA/PATH environment drift")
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
        requests = read_rows(Path(dataset) / "requests.jsonl")
        prepared = []
        for row in requests:
            ids = tokenizer.apply_chat_template(row["state"], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False)
            if not 0 < len(ids) <= 4096:
                raise ValueError("input budget exceeded")
            prepared.append(ids)
        tokenizer_seconds = time.perf_counter() - started
        load_started = time.perf_counter()
        llm = LLM(model=model_path, dtype="bfloat16", tensor_parallel_size=1,
                  max_model_len=8192, max_num_seqs=8, gpu_memory_utilization=0.80,
                  enable_prefix_caching=False, enforce_eager=True,
                  trust_remote_code=False, seed=20260930,
                  language_model_only=True, generation_config="vllm")
        connection.send(("loaded", {"python": platform.python_version(),
                                    "torch": str(torch.__version__),
                                    "transformers": str(transformers.__version__),
                                    "vllm": str(vllm.__version__), "cuda": str(torch.version.cuda),
                                    "device": torch.cuda.get_device_name(0), "precision": "bfloat16",
                                    "sampler_environment": os.environ["VLLM_USE_FLASHINFER_SAMPLER"],
                                    "tokenizer_seconds": tokenizer_seconds,
                                    "model_load_seconds": time.perf_counter() - load_started,
                                    "load_seconds": time.perf_counter() - started,
                                    "constraint_audit": audits}))
        vocab = json.loads((Path(model_path) / "config.json").read_text())
        vocab_size = vocab.get("text_config", vocab).get("vocab_size")
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("invalid vocabulary")
        for group in plan["groups"]:
            index = group["index"]
            indices = group["sequence_indices"]
            connection.send(("batch_start", index))
            begun = time.perf_counter()
            params = [SamplingParams(temperature=0.0, n=1,
                                     max_tokens=plan["requests"][i]["max_new_tokens"],
                                     min_tokens=0, ignore_eos=False, detokenize=False,
                                     seed=20260930, watermarking=False, top_p=1.0,
                                     top_k=0, presence_penalty=0.0,
                                     frequency_penalty=0.0, repetition_penalty=1.0)
                      for i in indices]
            results = llm.generate([{"prompt_token_ids": prepared[i]} for i in indices],
                                   sampling_params=params, use_tqdm=False)
            wall = time.perf_counter() - begun
            if len(results) != len(indices) or any(len(r.outputs) != 1 for r in results):
                raise ValueError("unexpected batch result count")
            batch = []
            for index_in_group, request in enumerate(results):
                i = indices[index_in_group]
                output = request.outputs[0]
                ids = list(output.token_ids)
                cap = plan["requests"][i]["max_new_tokens"]
                if (not 0 <= len(ids) <= cap or any(type(t) is not int or not 0 <= t < vocab_size for t in ids)
                        or str(output.finish_reason) not in ("stop", "length")):
                    raise ValueError("invalid generated tokens or finish reason")
                batch.append({"sequence_index": i, "request_id": requests[i]["request_id"],
                              "input_tokens": len(prepared[i]), "output_tokens": len(ids),
                              "finish_reason": str(output.finish_reason),
                              "response": tokenizer.decode(ids, skip_special_tokens=True)})
            connection.send(("batch", {"index": index, "wall_seconds": wall,
                                        "results": batch}))
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", {"type": type(exc).__name__, "message": str(exc)[:300]}))
    finally:
        connection.close()


def _atomic_rows(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(canonical(row) + "\n" for row in rows))
    temporary.replace(path)


def _score_batch(payload: dict, group: dict, requests: list[dict],
                 verifiers: list[dict], caps: list[dict], dataset: Path) -> list[dict]:
    expected = group["sequence_indices"]
    wall = payload.get("wall_seconds")
    if (payload.get("index") != group["index"] or type(wall) not in (int, float)
            or not math.isfinite(wall) or not 0 < wall <= group["deadline_seconds"]
            or not isinstance(payload.get("results"), list)
            or len(payload["results"]) != len(expected)):
        raise ValueError("batch shape/timing drift")
    outcomes = []
    for i, raw in zip(expected, payload["results"]):
        request = requests[i]
        if (raw.get("sequence_index") != i or raw.get("request_id") != request["request_id"]
                or type(raw.get("input_tokens")) is not int
                or not 0 < raw["input_tokens"] <= 4096
                or type(raw.get("output_tokens")) is not int
                or not 0 <= raw["output_tokens"] <= caps[i]["max_new_tokens"]
                or raw.get("finish_reason") not in ("stop", "length")
                or type(raw.get("response")) is not str):
            raise ValueError("request result drift")
        truncated = raw["finish_reason"] == "length"
        score = score_response(verifiers[i], raw["response"], dataset,
                               status="succeeded", truncated=truncated)
        if score["scorer_error"] is not None:
            raise ValueError("strict scorer error: " + score["scorer_error"])
        outcomes.append({"sequence_index": i, "request_id": request["request_id"],
                         "request_sha256": digest(request), "source_id": request["source_id"],
                         "family_id": request["family_id"], "split": "screening_dev",
                         "candidate": "4b", "repeat_id": 0, "status": "succeeded",
                         "response": raw["response"], "truncated": truncated,
                         "finish_reason": raw["finish_reason"], "error_type": None,
                         "usage": {"input_tokens": raw["input_tokens"],
                                   "output_tokens": raw["output_tokens"]},
                         "timing": {"batch_index": group["index"],
                                    "batch_completion_ms": wall * 1000,
                                    "scope": "batch completion latency; not serial cost savings"},
                         **score})
    return outcomes


def load_evidence(directory: Path, dataset: Path, feasibility: Path) -> tuple[dict, list[dict]]:
    """Replay all binding and official scores before considering an expansion gate."""
    directory = Path(directory)
    if (directory.is_symlink() or {p.name for p in directory.iterdir()} !=
            {"run.json", "plan.json", "outcomes.jsonl"}
            or any(p.is_symlink() for p in directory.iterdir())):
        raise ValueError("quality evidence artifacts drift")
    plan = strict_load((directory / "plan.json").read_text())
    validate_plan(plan, dataset, feasibility)
    run = strict_load((directory / "run.json").read_text())
    rows = read_rows(directory / "outcomes.jsonl")
    requests = read_rows(Path(dataset) / "requests.jsonl")
    verifiers = read_rows(Path(dataset) / "verifiers.jsonl")
    if (run.get("status") != "completed" or run.get("attempted") != 120
            or run.get("completed") != 120 or run.get("groups_completed") != 15
            or run.get("paid_api_calls") != 0 or run.get("economic_evaluable") is not False
            or run.get("plan_sha256") != digest(plan)
            or run.get("plan_file_sha256") != sha(directory / "plan.json")
            or run.get("outcomes_sha256") != sha(directory / "outcomes.jsonl")
            or run.get("manifest_sha256") != plan["manifest_sha256"]
            or run.get("prerequisite_evidence_hashes") != plan["prerequisite_evidence_hashes"]
            or run.get("model_identity") != plan["model_identity"]
            or run.get("weight_sha256") != plan["weight_sha256"]
            or type(run.get("wall_seconds")) not in (int, float)
            or not 0 < run["wall_seconds"] <= 900 or len(rows) != 120
            or len(run.get("batch_walls", [])) != 15):
        raise ValueError("incomplete or corrupt quality run")
    runtime = run.get("runtime")
    if (not isinstance(runtime, dict) or runtime.get("vllm") != v3.ENGINE_VERSION
            or runtime.get("sampler_environment") != "0"):
        raise ValueError("quality runtime drift")
    v2.validate_runtime({k: value for k, value in runtime.items()
                         if k not in ("vllm", "sampler_environment")},
                        {"constraint_audit": v4.specification(dataset)["constraint_audit"]})
    ordered = {row["sequence_index"]: row for row in rows
               if type(row.get("sequence_index")) is int}
    if len(ordered) != 120 or set(ordered) != set(range(120)):
        raise ValueError("duplicate or missing quality outcome")
    for group in plan["groups"]:
        wall = run["batch_walls"][group["index"]]
        if type(wall) not in (int, float) or not 0 < wall <= group["deadline_seconds"]:
            raise ValueError("batch wall drift")
        for i in group["sequence_indices"]:
            row, request = ordered[i], requests[i]
            score = score_response(verifiers[i], row.get("response"), dataset,
                                   status=row.get("status"), truncated=row.get("truncated"))
            if (row.get("request_id") != request["request_id"]
                    or row.get("request_sha256") != digest(request)
                    or row.get("source_id") != request["source_id"]
                    or row.get("family_id") != request["family_id"]
                    or row.get("split") != "screening_dev" or row.get("candidate") != "4b"
                    or row.get("repeat_id") != 0 or row.get("status") != "succeeded"
                    or type(row.get("response")) is not str or row.get("error_type") is not None
                    or row.get("finish_reason") not in ("stop", "length")
                    or row.get("truncated") != (row["finish_reason"] == "length")
                    or row.get("timing") != {"batch_index": group["index"],
                                             "batch_completion_ms": wall * 1000,
                                             "scope": "batch completion latency; not serial cost savings"}
                    or type(row.get("usage")) is not dict
                    or type(row["usage"].get("input_tokens")) is not int
                    or not 0 < row["usage"]["input_tokens"] <= 4096
                    or type(row["usage"].get("output_tokens")) is not int
                    or not 0 <= row["usage"]["output_tokens"] <= plan["requests"][i]["max_new_tokens"]
                    or any(row.get(k) != value for k, value in score.items())):
                raise ValueError("quality outcome/scoring drift")
    if (run.get("pass_count") != sum(row["pass"] for row in rows)
            or run.get("semantic_evaluable") != all(not row["truncated"] for row in rows)
            or run.get("expansion_gate") != expansion_gate(rows)):
        raise ValueError("quality gate drift")
    return run, rows


def execute(dataset, plan_path, model_path, evidence, output, *, context=None,
            clock=time.perf_counter) -> dict:
    started = clock()
    dataset, plan_path, model_path, evidence, output = map(
        Path, (dataset, plan_path, model_path, evidence, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, dataset, evidence)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("plan serialization drift")
    identity = model_identity(model_path, REVISIONS["4b"])
    validate_model_identity(identity, "4b")
    weight_hashes = v3.weight_identity(model_path)
    if output.exists():
        raise ValueError("output already exists")
    output.mkdir(parents=True)
    requests = read_rows(dataset / "requests.jsonl")
    verifiers = read_rows(dataset / "verifiers.jsonl")
    if len(requests) != 120 or len(verifiers) != 120:
        raise ValueError("request/verifier count drift")
    result = {"version": VERSION, "status": "running", "attempted": 0, "completed": 0,
              "semantic_evaluable": False, "economic_evaluable": False,
              "expansion_gate": False, "paid_api_calls": 0, "runtime": None,
              "model_identity": identity, "weight_sha256": weight_hashes,
              "plan_sha256": digest(plan), "plan_file_sha256": sha(plan_path),
              "prerequisite_evidence_hashes": plan["prerequisite_evidence_hashes"],
              "manifest_sha256": plan["manifest_sha256"],
              "groups_completed": 0, "batch_walls": []}
    atomic_json(output / "plan.json", plan)
    _atomic_rows(output / "outcomes.jsonl", [])
    atomic_json(output / "run.json", result)
    context = context or mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker,
                              args=(child, str(model_path.resolve()), str(dataset.resolve()), plan))
    rows, current, group_ready = [], None, False
    group_started = None
    try:
        if clock() - started >= GLOBAL_SECONDS:
            result["status"] = "stopped_timeout"
            return result
        process.start()
        child.close()
        while True:
            remaining = GLOBAL_SECONDS - (clock() - started)
            if current is not None:
                remaining = min(remaining, plan["groups"][current]["deadline_seconds"]
                                - (clock() - group_started))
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
                v2.validate_runtime({k: value for k, value in payload.items()
                                     if k not in ("vllm", "sampler_environment")},
                                    {"constraint_audit": v4.specification(dataset)["constraint_audit"]})
                result["runtime"] = payload
            elif kind == "batch_start" and result["runtime"] is not None and current is None:
                if type(payload) is not int or payload != result["groups_completed"]:
                    raise ValueError("batch order drift")
                current, group_started = payload, clock()
                result["attempted"] += len(plan["groups"][current]["sequence_indices"])
            elif kind == "batch" and current is not None:
                group = plan["groups"][current]
                if clock() - group_started > group["deadline_seconds"]:
                    raise ValueError("batch deadline exceeded")
                new_rows = _score_batch(payload, group, requests, verifiers,
                                        plan["requests"], dataset)
                rows.extend(new_rows)
                _atomic_rows(output / "outcomes.jsonl", rows)
                result["completed"] = len(rows)
                result["groups_completed"] += 1
                result["batch_walls"].append(payload["wall_seconds"])
                result["outcomes_sha256"] = sha(output / "outcomes.jsonl")
                current = None
            elif kind == "done" and current is None and len(rows) == 120:
                if clock() - started > GLOBAL_SECONDS:
                    raise ValueError("global quality deadline exceeded")
                if sorted(row["sequence_index"] for row in rows) != list(range(120)):
                    raise ValueError("incomplete distinct outcomes")
                result["status"] = "completed"
                result["semantic_evaluable"] = all(not row["truncated"] for row in rows)
                result["pass_count"] = sum(row["pass"] for row in rows)
                result["expansion_gate"] = expansion_gate(rows)
                break
            elif kind == "error":
                result["status"], result["error"] = "stopped_execution_error", payload
                break
            else:
                raise ValueError("worker protocol drift")
            atomic_json(output / "run.json", result)
    except Exception as exc:
        result["status"], result["error"] = "stopped_execution_error", {
            "type": type(exc).__name__, "message": str(exc)[:300]}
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
        result["outcomes_sha256"] = sha(output / "outcomes.jsonl")
        atomic_json(output / "run.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--feasibility-evidence", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze_plan:
        if args.plan.exists():
            raise ValueError("plan already exists")
        plan = specification(args.dataset, args.feasibility_evidence)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, plan)
        result = plan
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires model-path and output")
        result = execute(args.dataset, args.plan, args.model_path,
                         args.feasibility_evidence, args.output)
    print(canonical(result))
