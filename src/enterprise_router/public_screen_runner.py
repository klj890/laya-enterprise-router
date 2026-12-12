"""Frozen public screening execution; importing this module never loads a model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
import time

from .public_benchmark_protocol import audit, canonical, read_rows, sha, strict_load, verify

REVISIONS = {"4b": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "9b": "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}
TOKEN_BUDGETS = {"ifeval": 1024, "gsm8k": 256, "bbh": 256}
MANIFEST_SHA = "a46b4d9449029eb12ac153b0e2a4b159949160eb4561600b3716135391fc723b"
IDENTITY_NAMES = ("config.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json")
MODEL_IDENTITIES = {
    "4b": {"config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
           "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d"},
    "9b": {"config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
           "model.safetensors.index.json": "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5"},
}
for _identity in MODEL_IDENTITIES.values():
    _identity.update({"chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
                      "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8"})


def validate_model_identity(identity, candidate):
    if identity != MODEL_IDENTITIES[candidate]:
        raise ValueError("frozen model identity drift")


def model_identity(model_path, revision):
    snapshot = Path(model_path).resolve(strict=True)
    if not snapshot.is_dir() or snapshot.name != revision:
        raise ValueError("snapshot revision mismatch")
    identity = {}
    for name in IDENTITY_NAMES:
        source = snapshot / name
        try:
            resolved = source.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError("broken model identity") from exc
        if source.is_symlink():
            if snapshot.parent.name != "snapshots":
                raise ValueError("model symlink outside HF cache")
            blobs = snapshot.parent.parent / "blobs"
            if blobs.is_symlink() or not resolved.is_relative_to(blobs):
                raise ValueError("model symlink outside cache blobs")
        elif resolved.parent != snapshot:
            raise ValueError("model identity outside snapshot")
        if not resolved.is_file():
            raise ValueError("model identity is not a regular file")
        identity[name] = sha(resolved)
    return identity


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def finite_positive(value, maximum=None):
    return (type(value) in (int, float) and math.isfinite(value) and value > 0
            and (maximum is None or value <= maximum))


def valid_tokens(value, minimum, maximum):
    return type(value) is int and minimum <= value <= maximum


def specification(candidate):
    if candidate not in REVISIONS:
        raise ValueError("unknown candidate")
    return {"version": "public-screen-execution-v1", "candidate": candidate,
            "model_id": f"Qwen/Qwen3.5-{candidate.upper()}", "model_revision": REVISIONS[candidate],
            "precision": "bfloat16", "model_identity": MODEL_IDENTITIES[candidate], "request_count": 120, "split": "screening_dev",
            "generation": {"do_sample": False, "enable_thinking": False, "max_input_tokens": 4096,
                           "max_new_tokens_by_source": TOKEN_BUDGETS, "seed": 20260929},
            "budget": {"request_seconds": 30, "model_seconds": 900, "total_seconds": 1800,
                       "retry_count": 0},
            "expansion_gate": {"pass_min": 36, "pass_max": 114, "failure_min": 6, "failure_sources_min": 2},
            "quality_gate": {"oracle_min": 96, "oracle_gain_min": 12, "unique_each_min": 6, "sources_min": 2},
            "economic_gate": {"9b_pass_min": 96, "4b_pass_min": 36, "9b_unique_min": 12,
                              "resident_savings_min": 0.10, "downgrade_sources_min": 2},
            "paid_api_calls": 0}


def code_hashes():
    root = Path(__file__).resolve().parents[2]
    names = ["src/enterprise_router/public_screen_runner.py", "scripts/run_public_screen_4b.py", "scripts/run_public_screen_9b.py"]
    return {name: sha(root / name) for name in names}


def audit_data(dataset):
    manifest = audit(dataset)
    if sha(Path(dataset) / "manifest.json") != MANIFEST_SHA:
        raise ValueError("frozen manifest drift")
    return manifest


def freeze_plan(candidate, dataset, output, prerequisite=None):
    audit_data(dataset)
    plan = {**specification(candidate), "manifest_sha256": MANIFEST_SHA, "code_hashes": code_hashes()}
    if candidate == "9b":
        if prerequisite is None:
            raise ValueError("9B requires complete 4B evidence")
        _, _, hashes = load_evidence(prerequisite, dataset)
        if not expansion_gate(read_rows(Path(prerequisite) / "outcomes.jsonl")):
            raise ValueError("9B expansion feasibility gate failed")
        plan["prerequisite_4b_hashes"] = hashes
    output = Path(output)
    if output.exists():
        raise ValueError("plan already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, plan)
    return plan


def validate_plan(plan, candidate, dataset):
    audit_data(dataset)
    expected = {**specification(candidate), "manifest_sha256": MANIFEST_SHA, "code_hashes": code_hashes()}
    allowed = set(expected) | ({"prerequisite_4b_hashes"} if candidate == "9b" else set())
    if set(plan) != allowed or any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("frozen plan/config/code drift")


def score_response(verifier, response, dataset, *, status="succeeded", truncated=False):
    if status != "succeeded":
        return {"pass": False, "failure_type": status, "scorer_error": None}
    if truncated:
        return {"pass": False, "failure_type": "truncation", "scorer_error": None}
    try:
        # Official case checkers use langdetect internally; freeze its RNG too.
        from langdetect import DetectorFactory
        DetectorFactory.seed = 20260929
        passed = bool(verify(verifier, response, Path(dataset) / "sources/ifeval"))
        return {"pass": passed, "failure_type": None if passed else "strict_mismatch", "scorer_error": None}
    except Exception as exc:
        return {"pass": False, "failure_type": "scorer_error", "scorer_error": type(exc).__name__}


def expansion_gate(outcomes):
    failures = [row for row in outcomes if not row["pass"]]
    passed = sum(row["pass"] for row in outcomes)
    return (len(outcomes) == 120 and all(row["status"] == "succeeded" and row["failure_type"] in (None, "strict_mismatch") for row in outcomes)
            and 36 <= passed <= 114 and len(failures) >= 6 and len({row["source_id"] for row in failures}) >= 2)


def paired_gates(four, nine):
    complete = (len(four) == len(nine) == 120 and [r["request_id"] for r in four] == [r["request_id"] for r in nine]
                and all(r["status"] == "succeeded" and r["failure_type"] in (None, "strict_mismatch") for r in four + nine))
    if not complete:
        return {"evaluable": False, "quality_evaluable": False, "economic_evaluable": False,
                "quality_pass": False, "economic_pass": False}
    n4, n9 = sum(r["pass"] for r in four), sum(r["pass"] for r in nine)
    unique4 = [a for a, b in zip(four, nine) if a["pass"] and not b["pass"]]
    unique9 = [b for a, b in zip(four, nine) if b["pass"] and not a["pass"]]
    changed_sources = len({r["source_id"] for r in unique4 + unique9})
    oracle = n9 + len(unique4)
    quality = (oracle >= 96 and oracle - max(n4, n9) >= 12 and min(len(unique4), len(unique9)) >= 6
               and len({r["source_id"] for r in unique4 + unique9}) >= 2)
    # First request is cold; exclude it from resident savings, retain all 120 quality outcomes.
    def timing(row):
        value = row.get("timing")
        return value if isinstance(value, dict) else {}
    resident = [(a, b) for a, b in zip(four, nine) if timing(a).get("cold_start") is False and timing(b).get("cold_start") is False]
    valid_timing = (len(resident) == 119
                    and all(type(timing(row).get("cold_start")) is bool and timing(row)["cold_start"] == (index == 0)
                            for rows in (four, nine) for index, row in enumerate(rows))
                    and all(finite_positive(timing(row).get("end_to_end_ms"), 30000) for row in four + nine))
    savings = None
    downgrades = []
    if valid_timing:
        baseline = sum(b["timing"]["end_to_end_ms"] for a, b in resident)
        selected = 0.0
        for a, b in resident:
            safe = a["pass"] or not b["pass"]
            choose4 = safe and a["timing"]["end_to_end_ms"] < b["timing"]["end_to_end_ms"]
            selected += (a if choose4 else b)["timing"]["end_to_end_ms"]
            if choose4 and a["pass"]:
                downgrades.append(a)
        savings = 1 - selected / baseline
    economic = (changed_sources >= 2 and n9 >= 96 and n4 >= 36 and len(unique9) >= 12 and savings is not None and savings >= .10
                and len({r["source_id"] for r in downgrades}) >= 2)
    return {"evaluable": True, "quality_evaluable": True, "economic_evaluable": valid_timing,
            "4b_pass": n4, "9b_pass": n9, "oracle_pass": oracle,
            "4b_unique": len(unique4), "9b_unique": len(unique9), "quality_pass": quality,
            "economic_pass": economic, "resident_oracle_savings": savings,
            "resident_pairs": len(resident), "cost_scope": "serial measured resident completion latency; switching/queue/network excluded"}


def load_evidence(directory, dataset):
    directory = Path(directory)
    if directory.is_symlink() or any(p.is_symlink() for p in directory.rglob("*")):
        raise ValueError("evidence symlink")
    if {p.name for p in directory.iterdir()} != {"run.json", "outcomes.jsonl", "plan.json"}:
        raise ValueError("extra/missing evidence artifacts")
    run = strict_load((directory / "run.json").read_text())
    rows = read_rows(directory / "outcomes.jsonl")
    requests = read_rows(Path(dataset) / "requests.jsonl")
    validate_plan(run["plan"], "4b", dataset)
    saved_plan = strict_load((directory / "plan.json").read_text())
    canonical_plan_file = (json.dumps(run["plan"], ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if (run.get("status") != "completed" or run.get("completed") != 120 or run.get("attempted") != 120
            or run.get("outcomes_sha256") != sha(directory / "outcomes.jsonl")
            or run.get("plan_sha256") != digest(run["plan"]) or len(rows) != 120
            or run.get("manifest_sha256") != MANIFEST_SHA
            or saved_plan != run["plan"]
            or (directory / "plan.json").read_bytes() != canonical_plan_file
            or run.get("plan_file_sha256") != hashlib.sha256(canonical_plan_file).hexdigest()
            or not finite_positive(run.get("wall_seconds"), 900)):
        raise ValueError("incomplete/corrupt 4B evidence")
    runtime = run.get("runtime", {})
    if (runtime.get("precision") != "bfloat16"
            or any(type(runtime.get(k)) is not str or not runtime[k].strip() for k in ("device", "python", "torch", "transformers", "cuda"))
            or any(not finite_positive(runtime.get(k), 900) for k in ("load_seconds", "model_load_seconds", "tokenizer_preflight_seconds"))
            or any(not valid_tokens(runtime.get(k), 1, 10**15) for k in ("max_memory_allocated_bytes", "max_memory_reserved_bytes"))):
        raise ValueError("4B runtime identity missing")
    identity = run.get("model_identity", {})
    identity_names = set(IDENTITY_NAMES)
    if (set(identity) != identity_names or any(type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in identity.values())):
        raise ValueError("4B model identity invalid")
    validate_model_identity(identity, "4b")
    outcome_keys = {"sequence_index", "request_id", "request_sha256", "source_id", "family_id", "split", "candidate", "repeat_id", "status", "response", "truncated", "error_type", "max_memory_allocated_bytes", "max_memory_reserved_bytes", "pass", "failure_type", "scorer_error", "usage", "timing"}
    verifiers = read_rows(Path(dataset) / "verifiers.jsonl")
    for index, (row, request, verifier) in enumerate(zip(rows, requests, verifiers)):
        if (set(row) != outcome_keys or row["request_id"] != request["request_id"] or row["request_sha256"] != digest(request)
                or row["source_id"] != request["source_id"] or row["sequence_index"] != index
                or type(row["sequence_index"]) is not int or type(row["repeat_id"]) is not int
                or row["candidate"] != "4b" or row["repeat_id"] != 0 or row["split"] != "screening_dev" or row["family_id"] != request["family_id"]
                or type(row["pass"]) is not bool or type(row["truncated"]) is not bool
                or row["status"] != "succeeded" or type(row["response"]) is not str or row["error_type"] is not None
                or set(row["timing"]) != {"cold_start", "time_to_first_token_ms", "end_to_end_ms"}
                or type(row["timing"]["cold_start"]) is not bool or row["timing"]["cold_start"] != (index == 0)
                or row["timing"]["time_to_first_token_ms"] is not None
                or set(row["usage"]) != {"input_tokens", "output_tokens"}
                or not valid_tokens(row["usage"]["output_tokens"], 0, TOKEN_BUDGETS[row["source_id"]])
                or not valid_tokens(row["usage"]["input_tokens"], 1, 4096)
                or not finite_positive(row["timing"]["end_to_end_ms"], 30000)
                or any(not valid_tokens(row[k], 1, 10**15) for k in ("max_memory_allocated_bytes", "max_memory_reserved_bytes"))):
            raise ValueError("4B request binding drift")
        result = score_response(verifier, row["response"], dataset, status=row["status"], truncated=row["truncated"])
        if any(row[k] != result[k] for k in result):
            raise ValueError("4B scoring drift")
    return run, rows, {name: sha(directory / name) for name in ("run.json", "outcomes.jsonl", "plan.json")}


def _worker(connection, model_path, plan, rows):
    """Child owns CUDA; parent terminates it on hard wall deadlines."""
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        started = time.perf_counter()
        torch.manual_seed(20260929)
        if not torch.cuda.is_available():
            raise ValueError("CUDA required")
        torch.cuda.manual_seed_all(20260929)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        prepared = []
        for row in rows:
            prompt = tokenizer.apply_chat_template(row["state"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            if inputs["input_ids"].shape[1] > 4096:
                raise ValueError("input budget exceeded")
            prepared.append(inputs)
        preflight_seconds = time.perf_counter() - started
        model_load_started = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda").eval()
        torch.cuda.synchronize()
        connection.send(("loaded", {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda,
                                   "device": torch.cuda.get_device_name(0), "precision": "bfloat16", "load_seconds": time.perf_counter() - started,
                                   "tokenizer_preflight_seconds": preflight_seconds, "model_load_seconds": time.perf_counter() - model_load_started,
                                   "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(), "max_memory_reserved_bytes": torch.cuda.max_memory_reserved()}))
        for index, (row, cpu_inputs) in enumerate(zip(rows, prepared)):
            count = int(cpu_inputs["input_ids"].shape[1])
            inputs = cpu_inputs.to("cuda")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            connection.send(("request_start", {"index": index, "input_tokens": count}))
            started = time.perf_counter()
            limit = TOKEN_BUDGETS[row["source_id"]]
            try:
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=False, max_new_tokens=limit, use_cache=True)
                torch.cuda.synchronize()
                ids = generated[0, count:]
                eos = model.generation_config.eos_token_id
                eos_ids = set(eos if isinstance(eos, list) else [eos])
                response = tokenizer.decode(ids, skip_special_tokens=True)
                truncated = len(ids) >= limit and int(ids[-1]) not in eos_ids
                result = {"status": "succeeded", "response": response, "truncated": truncated, "error_type": None, "output_tokens": len(ids)}
            except torch.cuda.OutOfMemoryError as exc:
                result = {"status": "oom", "response": None, "truncated": False, "error_type": type(exc).__name__, "output_tokens": 0}
            result.update({"end_to_end_ms": (time.perf_counter() - started) * 1000,
                           "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(), "max_memory_reserved_bytes": torch.cuda.max_memory_reserved()})
            connection.send(("outcome", result))
            if result["status"] != "succeeded":
                break
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", type(exc).__name__))
    finally:
        connection.close()


def execute(candidate, dataset, plan_path, model_path, output, prerequisite=None):
    dataset, plan_path, model_path, output = map(Path, (dataset, plan_path, model_path, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, candidate, dataset)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("plan file serialization drift")
    prior_run, prior_rows, prior_hashes = (None, None, None)
    if candidate == "9b":
        if prerequisite is None:
            raise ValueError("4B evidence required")
        prior_run, prior_rows, prior_hashes = load_evidence(prerequisite, dataset)
        if plan["prerequisite_4b_hashes"] != prior_hashes or not expansion_gate(prior_rows):
            raise ValueError("4B prerequisite drift/gate failed")
    resolved = model_path.resolve()
    identity = model_identity(model_path, plan["model_revision"])
    validate_model_identity(identity, candidate)
    if output.exists():
        raise ValueError("output must not exist")
    output.mkdir(parents=True)
    atomic_json(output / "plan.json", plan)
    rows = read_rows(dataset / "requests.jsonl")
    verifiers = read_rows(dataset / "verifiers.jsonl")
    run = {"version": "public-screen-run-v1", "plan": plan, "plan_sha256": digest(plan), "plan_file_sha256": sha(plan_path),
           "manifest_sha256": MANIFEST_SHA, "model_identity": identity, "status": "running", "attempted": 0, "completed": 0,
           "runtime": None, "paid_api_calls": 0, "prerequisite_4b_hashes": prior_hashes, "started_unix": time.time()}
    atomic_json(output / "run.json", run)
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(child, str(resolved), plan, rows))
    started = time.perf_counter()
    worker_started = False
    outcomes, current = [], None
    request_started = None
    limit = min(900, 1800 - (prior_run["wall_seconds"] if prior_run else 0))
    try:
        process.start()
        worker_started = True
        child.close()
        while True:
            remaining = limit - (time.perf_counter() - started)
            if current is not None:
                remaining = min(remaining, 30 - (time.perf_counter() - request_started))
            if remaining <= 0 or not parent.poll(max(0, remaining)):
                kind, payload = "timeout", None
            else:
                try:
                    kind, payload = parent.recv()
                except EOFError:
                    kind, payload = "error", "WorkerExited"
            if kind == "loaded":
                run["runtime"] = payload
                atomic_json(output / "run.json", run)
                continue
            if kind == "request_start":
                current = payload
                request_started = time.perf_counter()
                continue
            if kind == "done":
                run["status"] = "completed" if len(outcomes) == 120 else "stopped"
                break
            if kind in ("timeout", "error"):
                run["status"] = "stopped_" + kind
                if current is None:
                    run["error_type"] = payload or "load_wall_budget"
                    break
                payload = {"status": "timeout" if kind == "timeout" else "execution_error", "response": None, "truncated": False,
                           "error_type": payload, "output_tokens": 0, "end_to_end_ms": (time.perf_counter() - request_started) * 1000,
                           "max_memory_allocated_bytes": None, "max_memory_reserved_bytes": None}
            if current is None or kind not in ("outcome", "timeout", "error"):
                raise ValueError("worker protocol error")
            index = current["index"]
            row = rows[index]
            if payload["end_to_end_ms"] > 30000:
                payload["status"] = "timeout"
            score = score_response(verifiers[index], payload["response"], dataset, status=payload["status"], truncated=payload["truncated"])
            outcome = {"sequence_index": index, "request_id": row["request_id"], "request_sha256": digest(row),
                       "source_id": row["source_id"], "family_id": row["family_id"], "split": "screening_dev", "candidate": candidate, "repeat_id": 0,
                       **{k: payload[k] for k in ("status", "response", "truncated", "error_type", "max_memory_allocated_bytes", "max_memory_reserved_bytes")}, **score,
                       "usage": {"input_tokens": current["input_tokens"], "output_tokens": payload["output_tokens"]},
                       "timing": {"cold_start": index == 0, "time_to_first_token_ms": None, "end_to_end_ms": payload["end_to_end_ms"]}}
            outcomes.append(outcome)
            with (output / "outcomes.jsonl").open("a") as stream:
                stream.write(canonical(outcome) + "\n")
                stream.flush()
            run["attempted"] += 1
            run["completed"] += int(payload["status"] == "succeeded")
            atomic_json(output / "run.json", run)
            current = None
            if score["failure_type"] not in (None, "strict_mismatch"):
                run["status"] = "stopped_" + score["failure_type"]
                break
    except BaseException as exc:
        run["status"] = "stopped_execution_error"
        run["error_type"] = type(exc).__name__
        raise
    finally:
        if worker_started:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        child.close()
        parent.close()
        run["wall_seconds"] = time.perf_counter() - started
        run["ended_unix"] = time.time()
        run["outcomes_sha256"] = sha(output / "outcomes.jsonl") if (output / "outcomes.jsonl").exists() else None
        run["failure_counts"] = dict(Counter(r["failure_type"] for r in outcomes if r["failure_type"]))
        run["pass_count"] = sum(r["pass"] for r in outcomes)
        run["9b_expansion_feasibility"] = candidate == "4b" and run["status"] == "completed" and expansion_gate(outcomes)
        if candidate == "9b":
            run["paired_gates"] = paired_gates(prior_rows, outcomes)
        atomic_json(output / "run.json", run)
    return run


def main(candidate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prerequisite-4b", type=Path)
    args = parser.parse_args()
    if args.freeze_plan:
        result = freeze_plan(candidate, args.dataset, args.plan, args.prerequisite_4b)
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires --model-path and --output")
        result = execute(candidate, args.dataset, args.plan, args.model_path, args.output, args.prerequisite_4b)
    print(canonical(result))
