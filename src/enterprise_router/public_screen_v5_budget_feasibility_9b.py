"""Frozen 9B batch-eight synthetic throughput gate; no public quality inference."""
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
from . import public_screen_v4b_batch_quality as v4b
from .public_benchmark_protocol import canonical, read_rows, sha, strict_load
from .public_screen_runner import (MODEL_IDENTITIES, REVISIONS, atomic_json, digest,
                                   model_identity, validate_model_identity)


VERSION = "public-screen-v5-batch8-9b-budget-feasibility"
ROOT = Path(__file__).resolve().parents[2]
GLOBAL_SECONDS = 180
WEIGHT_NAMES = tuple(f"model.safetensors-{index:05d}-of-00004.safetensors"
                     for index in range(1, 5))
WEIGHT_SHA256 = dict(zip(WEIGHT_NAMES, (
    "db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e",
    "31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330",
    "7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec",
    "b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6",
)))


def weight_identity(model_path: Path) -> dict[str, str]:
    snapshot = Path(model_path).resolve(strict=True)
    index = strict_load((snapshot / "model.safetensors.index.json").read_text())
    if set(index.get("weight_map", {}).values()) != set(WEIGHT_NAMES):
        raise ValueError("9B weight shard set drift")
    blobs = snapshot.parent.parent / "blobs"
    hashes = {}
    for name in WEIGHT_NAMES:
        source = snapshot / name
        target = source.resolve(strict=True)
        if (not source.is_symlink() or blobs.is_symlink()
                or not target.is_relative_to(blobs) or not target.is_file()):
            raise ValueError("unsafe 9B weight shard")
        state = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                state.update(chunk)
        hashes[name] = state.hexdigest()
    if hashes != WEIGHT_SHA256:
        raise ValueError("9B weight bytes drift")
    return hashes


def prerequisite(directory: Path, dataset: Path) -> tuple[dict, dict[str, str]]:
    run, rows = v4b.load_evidence(directory, dataset,
                                  ROOT / "reports/evidence/public-screen-v4-batch8-4b-feasibility-v1")
    mismatches = [row for row in rows if row["failure_type"] == "strict_mismatch"]
    passed = sum(row["pass"] for row in rows)
    if (not 36 <= passed <= 114 or len(mismatches) < 6
            or len({row["source_id"] for row in mismatches}) < 2
            or any(row["status"] != "succeeded" or row["scorer_error"] is not None
                   or row["failure_type"] not in (None, "strict_mismatch", "truncation")
                   for row in rows)):
        raise ValueError("4B fixed-budget expansion admission failed")
    directory = Path(directory)
    return ({"pass": passed, "strict_mismatch": len(mismatches),
             "strict_mismatch_sources": sorted({row["source_id"] for row in mismatches}),
             "truncation": sum(row["failure_type"] == "truncation" for row in rows),
             "quality_run_version": run["version"],
             "economic_evaluable": False},
            {name: sha(directory / name) for name in ("plan.json", "run.json", "outcomes.jsonl")})


def code_hashes() -> dict[str, str]:
    names = ("src/enterprise_router/public_screen_v5_budget_feasibility_9b.py",
             "scripts/run_public_screen_v5_budget_feasibility_9b.py")
    return {**v4b.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset: Path, four_evidence: Path) -> dict:
    four_gate, hashes = prerequisite(four_evidence, dataset)
    base = v4.specification(dataset)
    return {**base, "version": VERSION, "candidate": "9b", "model_id": "Qwen/Qwen3.5-9B",
            "model_revision": REVISIONS["9b"], "model_identity": MODEL_IDENTITIES["9b"],
            "weight_sha256": WEIGHT_SHA256, "code_hashes": code_hashes(),
            "prerequisite_4b_evidence_hashes": hashes,
            "prerequisite_4b_admission": four_gate,
            "constraint_audit": base["constraint_audit"],
            "engine": {**base["engine"], "model_architecture": "Qwen3.5-9B"},
            "input_audit": {"source": "all 120 original public requests",
                            "tokenizer_call": "apply_chat_template(tokenize=True,return_dict=False,enable_thinking=False)",
                            "shape": "list[int] length 1..4096", "before_model_load": True,
                            "v4_length_audit_valid": False},
            "quality_execution": False, "paid_api_calls": 0}


def validate_plan(plan: dict, dataset: Path, four_evidence: Path) -> None:
    if plan != specification(dataset, four_evidence):
        raise ValueError("frozen 9B budget plan drift")


def token_ids(ids) -> list[int]:
    if (type(ids) is not list or not 0 < len(ids) <= 4096
            or any(type(value) is not int or value < 0 for value in ids)):
        raise ValueError("invalid 9B tokenizer input_ids")
    return ids


def _worker(connection, model_path: str, dataset: str) -> None:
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
        lengths = []
        for row in read_rows(Path(dataset) / "requests.jsonl"):
            ids = tokenizer.apply_chat_template(row["state"], tokenize=True,
                                                add_generation_prompt=True,
                                                enable_thinking=False, return_dict=False)
            lengths.append(len(token_ids(ids)))
        if len(lengths) != 120:
            raise ValueError("9B input audit incomplete")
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
                                    "constraint_audit": audits, "audited_request_count": len(lengths),
                                    "input_token_min": min(lengths), "input_token_max": max(lengths)}))
        special = set(tokenizer.all_special_ids)
        token = next(i for i in range(tokenizer.vocab_size) if i not in special)
        model_config = json.loads((Path(model_path) / "config.json").read_text())
        vocab_size = model_config.get("text_config", model_config).get("vocab_size")
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("invalid 9B vocabulary")
        for index, (n_input, n_output, _) in enumerate(v4.PROBES):
            connection.send(("start", index))
            begun = time.perf_counter()
            params = SamplingParams(temperature=0.0, n=1, max_tokens=n_output,
                                    min_tokens=n_output, ignore_eos=True, detokenize=False,
                                    seed=20260930, watermarking=False, top_p=1.0, top_k=0,
                                    presence_penalty=0.0, frequency_penalty=0.0,
                                    repetition_penalty=1.0)
            prompts = [{"prompt_token_ids": [token] * n_input} for _ in range(8)]
            result = llm.generate(prompts, sampling_params=params, use_tqdm=False)
            wall = time.perf_counter() - begun
            if len(result) != 8 or any(len(request.outputs) != 1 for request in result):
                raise ValueError("unexpected 9B batch output count")
            outputs = [request.outputs[0] for request in result]
            for output in outputs:
                ids = list(output.token_ids)
                if (len(ids) != n_output
                        or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)):
                    raise ValueError("invalid 9B generated tokens")
            connection.send(("measurement", {"index": index, "status": "succeeded",
                                             "batch_size": 8,
                                             "input_tokens_per_sequence": n_input,
                                             "output_tokens_per_sequence": n_output,
                                             "finish_reasons": [str(out.finish_reason) for out in outputs],
                                             "wall_seconds": wall}))
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", {"type": type(exc).__name__, "message": str(exc)[:300]}))
    finally:
        connection.close()


def execute(dataset, plan_path, model_path, four_evidence, output,
            *, context=None, clock=time.perf_counter) -> dict:
    started = clock()
    dataset, plan_path, model_path, four_evidence, output = map(
        Path, (dataset, plan_path, model_path, four_evidence, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, dataset, four_evidence)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("9B plan serialization drift")
    identity = model_identity(model_path, REVISIONS["9b"])
    validate_model_identity(identity, "9b")
    weights = weight_identity(model_path)
    if output.exists():
        raise ValueError("output already exists")
    output.mkdir(parents=True)
    result = {"version": VERSION, "status": "running", "execution_ready": False,
              "measurements": [], "runtime": None, "plan_sha256": digest(plan),
              "plan_file_sha256": sha(plan_path), "model_identity": identity,
              "weight_sha256": weights, "prerequisite_4b_evidence_hashes":
              plan["prerequisite_4b_evidence_hashes"],
              "quality_execution": False, "paid_api_calls": 0}
    atomic_json(output / "plan.json", plan)
    atomic_json(output / "feasibility.json", result)
    context = context or mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker,
                              args=(child, str(model_path.resolve()), str(dataset.resolve())))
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
                remaining = min(remaining, v4.PROBES[current][2] - (clock() - request_started))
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
                        or payload.get("sampler_environment") != "0"
                        or payload.get("audited_request_count") != 120
                        or type(payload.get("input_token_min")) is not int
                        or type(payload.get("input_token_max")) is not int
                        or not 0 < payload["input_token_min"] <= payload["input_token_max"] <= 4096):
                    raise ValueError("9B runtime/input audit drift")
                v2.validate_runtime({k: value for k, value in payload.items()
                                     if k not in ("vllm", "sampler_environment")},
                                    {"constraint_audit": plan["constraint_audit"]})
                result["runtime"] = payload
            elif kind == "start" and result["runtime"] is not None and current is None and payload == len(result["measurements"]):
                current, request_started = payload, clock()
            elif kind == "measurement" and current is not None:
                v4.validate_measurement(payload, current)
                if clock() - request_started > v4.PROBES[current][2]:
                    raise ValueError("9B probe deadline exceeded")
                result["measurements"].append(payload)
                current = None
                if len(result["measurements"]) == 2:
                    early = v4.budget_gate(result["measurements"], clock() - started, early=True)
                    if early["predicted_model_seconds"] > 900:
                        result.update(early)
                        result["status"] = "stopped_early_infeasible"
                        break
            elif kind == "done" and current is None and len(result["measurements"]) == len(v4.PROBES):
                if clock() - started > GLOBAL_SECONDS:
                    raise ValueError("9B global probe deadline exceeded")
                result["status"] = "completed"
                result.update(v4.budget_gate(result["measurements"], clock() - started))
                break
            elif kind == "error":
                result["status"], result["error"] = "stopped_execution_error", payload
                break
            else:
                raise ValueError("9B worker protocol drift")
            atomic_json(output / "feasibility.json", result)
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
        atomic_json(output / "feasibility.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--four-evidence", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze_plan:
        if args.plan.exists():
            raise ValueError("plan already exists")
        result = specification(args.dataset, args.four_evidence)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, result)
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires model-path and output")
        result = execute(args.dataset, args.plan, args.model_path,
                         args.four_evidence, args.output)
    print(canonical(result))
