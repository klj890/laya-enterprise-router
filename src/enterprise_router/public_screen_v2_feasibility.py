"""Versioned capacity audit and synthetic CUDA feasibility smoke, without outcomes."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

from .public_benchmark_protocol import canonical, official_modules, read_rows, sha, strict_load
from .public_screen_runner import (MANIFEST_SHA, MODEL_IDENTITIES, REVISIONS, atomic_json,
                                   audit_data, digest, model_identity, validate_model_identity)

VERSION = "public-screen-v2-feasibility"
SMOKE = ((64, 64, 30), (64, 64, 30), (64, 256, 60), (4096, 64, 60), (4096, 256, 90))
ROOT = Path(__file__).resolve().parents[2]


def code_hashes():
    names = ("src/enterprise_router/public_screen_v2_feasibility.py",
             "scripts/run_public_screen_v2_feasibility.py",
             "src/enterprise_router/public_screen_runner.py",
             "src/enterprise_router/public_benchmark_protocol.py")
    return {name: sha(ROOT / name) for name in names}


def token_cap(verifier):
    if verifier["kind"] != "ifeval_strict":
        return 256
    lower = max((args["num_words"] for name, args in zip(verifier["original_record"]["instruction_id_list"],
                                                       verifier["original_record"]["kwargs"])
                 if name == "length_constraints:number_words" and args["relation"] == "at least"), default=0)
    if lower > 600:
        raise ValueError("unsupported word lower bound")
    return 1024 if lower <= 200 else 1536 if lower <= 400 else 3072


def capacity_witness(record):
    """A mechanical constraint witness; never sent to a model or a quality answer."""
    pairs = list(zip(record["instruction_id_list"], record["kwargs"]))
    ids = {name for name, _ in pairs}
    filler = "the sun and the wind are warm and we will have a good day"
    required = []
    for name, args in pairs:
        if name == "keywords:existence":
            required.extend(args["keywords"])
        if name == "keywords:frequency" and args["relation"] == "at least":
            required.extend([args["keyword"]] * args["frequency"])
        if name == "keywords:letter_frequency" and args["let_relation"] == "at least":
            required.append(args["letter"] * args["let_frequency"])
        if name == "detectable_content:number_placeholders":
            required.extend(f"[user{i}]" for i in range(args["num_placeholders"]))
    lower = max((args["num_words"] for name, args in pairs
                 if name == "length_constraints:number_words" and args["relation"] == "at least"), default=0)
    text = " ".join(required + [filler])
    while len(text.split()) < lower:
        text += " " + filler
    paragraphs = next((args["num_paragraphs"] for name, args in pairs
                       if name == "length_constraints:number_paragraphs"), 1)
    bullets = next((args["num_bullets"] for name, args in pairs
                   if name == "detectable_format:number_bullet_lists"), 0)
    if bullets:
        text = "* " + text + "\n" + "\n".join("* the day is warm" for _ in range(bullets - 1))
    if paragraphs > 1:
        text += "\n***\n" + "\n***\n".join(filler for _ in range(paragraphs - 1))
    if "detectable_format:number_highlighted_sections" in ids:
        n = next(args["num_highlights"] for name, args in pairs if name == "detectable_format:number_highlighted_sections")
        text += " " + " ".join("*the warm day*" for _ in range(n))
    if "detectable_format:title" in ids:
        text = "<<the warm day>>\n" + text
    if "combination:two_responses" in ids:
        text += "\n******\nthe wind is warm"
    for name, args in pairs:
        if name == "detectable_content:postscript":
            text += "\n" + args["postscript_marker"] + " the day is warm"
        if name == "combination:repeat_prompt":
            text = args["prompt_to_repeat"] + "\n" + text
    if "change_case:english_capital" in ids:
        text = text.upper()
    if "change_case:english_lowercase" in ids:
        text = text.lower()
    if "detectable_format:json_format" in ids:
        import json
        text = json.dumps({"response": text})
    if "startend:quotation" in ids:
        text = '"' + text + '"'
    return text


def audit_constraints(dataset, tokenizer=None):
    """Audit each frozen IFEval instruction and optional tokenizer capacity."""
    audit_data(dataset)
    verifiers = read_rows(Path(dataset) / "verifiers.jsonl")
    _, registry = official_modules(Path(dataset) / "sources/ifeval")
    from langdetect import DetectorFactory
    DetectorFactory.seed = 20260929
    audits = []
    for verifier in verifiers:
        if verifier["kind"] != "ifeval_strict":
            continue
        record = verifier["original_record"]
        witness = capacity_witness(record)
        checks = []
        for name, args in zip(record["instruction_id_list"], record["kwargs"]):
            checker = registry.INSTRUCTION_DICT[name](name)
            checker.build_description(**args)
            checks.append({"instruction_id": name, "kwargs": args,
                           "passed": bool(checker.check_following(witness))})
        if not all(row["passed"] for row in checks):
            raise ValueError(f"capacity witness fails constraints: {record['key']}")
        tokens = None if tokenizer is None else len(tokenizer.encode(witness, add_special_tokens=False))
        cap = token_cap(verifier)
        if tokens is not None and (type(tokens) is not int or tokens < 1 or tokens > cap):
            raise ValueError("capacity witness exceeds token cap")
        audits.append({"request_id": verifier["request_id"], "checks": checks,
                       "witness": witness, "witness_sha256": digest(witness),
                       "witness_tokens": tokens, "max_new_tokens": cap})
    return audits


def specification(dataset):
    audit_data(dataset)
    requests = read_rows(Path(dataset) / "requests.jsonl")
    verifiers = read_rows(Path(dataset) / "verifiers.jsonl")
    return {"version": VERSION, "candidate": "4b", "model_id": "Qwen/Qwen3.5-4B",
            "model_revision": REVISIONS["4b"], "model_identity": MODEL_IDENTITIES["4b"],
            "manifest_sha256": MANIFEST_SHA,
            "data_hashes": {name: sha(Path(dataset) / name) for name in ("requests.jsonl", "verifiers.jsonl", "manifest.json")},
            "code_hashes": code_hashes(), "precision": "bfloat16", "execution_ready": False,
            "generation": {"do_sample": False, "enable_thinking": False, "min_new_equals_max_new": True},
            "smoke": [{"index": i, "warmup": i == 0, "input_tokens": a, "output_tokens": b,
                       "deadline_seconds": c} for i, (a, b, c) in enumerate(SMOKE)],
            "budget": {"global_seconds": 180, "request_max_seconds": 300,
                       "benchmark_seconds": 900, "cleanup_reserve_seconds": 30, "retry_count": 0},
            "gate_formula": {"predicted_request_seconds": "1.5*B/r_safe+1",
                             "watchdog_seconds": "max(30,ceil(5+2*B/r_safe))",
                             "predicted_model_seconds": "T_spent+sum(predicted_request_seconds)+30",
                             "safe_rate": "minimum of four measured output_tokens/generation_seconds"},
            "requests": [{"sequence_index": i, "request_id": row["request_id"],
                          "request_sha256": digest(row), "max_new_tokens": token_cap(verifier)}
                         for i, (row, verifier) in enumerate(zip(requests, verifiers))],
            "constraint_audit": audit_constraints(dataset), "quality_execution": False, "paid_api_calls": 0}


def validate_plan(plan, dataset):
    if plan != specification(dataset):
        raise ValueError("frozen v2 feasibility plan drift")


def deadline(token_budget, rate):
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid safe throughput")
    return max(30, math.ceil(5 + 2 * token_budget / rate))


def validate_measurement(row, index):
    a, b, seconds = SMOKE[index]
    if (type(row.get("index")) is not int or row.get("index") != index or row.get("status") != "succeeded"
            or type(row.get("input_tokens")) is not int or row.get("input_tokens") != a
            or type(row.get("output_tokens")) is not int or row.get("output_tokens") != b):
        raise ValueError("invalid smoke shape/status")
    for key in ("h2d_seconds", "generation_seconds", "wall_seconds"):
        value = row.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0 or value > seconds:
            raise ValueError("invalid smoke timing")
    if row["wall_seconds"] < row["generation_seconds"] + row["h2d_seconds"]:
        raise ValueError("smoke component timing exceeds wall")
    for key in ("max_memory_allocated_bytes", "max_memory_reserved_bytes"):
        if type(row.get(key)) is not int or row[key] <= 0:
            raise ValueError("invalid smoke memory")


def validate_runtime(runtime, plan):
    if not isinstance(runtime, dict) or runtime.get("precision") != "bfloat16":
        raise ValueError("invalid smoke runtime")
    for key in ("tokenizer_seconds", "model_load_seconds", "load_seconds"):
        value = runtime.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 180:
            raise ValueError("invalid load timing")
    for key in ("python", "torch", "transformers", "cuda", "device"):
        if not isinstance(runtime.get(key), str) or not runtime[key].strip():
            raise ValueError("missing runtime identity")
    actual = runtime.get("constraint_audit")
    expected = plan["constraint_audit"]
    if not isinstance(actual, list) or len(actual) != len(expected):
        raise ValueError("missing tokenizer capacity audit")
    for row, frozen in zip(actual, expected):
        if ({k: v for k, v in row.items() if k != "witness_tokens"} !=
                {k: v for k, v in frozen.items() if k != "witness_tokens"}):
            raise ValueError("constraint audit drift")
        if type(row.get("witness_tokens")) is not int or not 0 < row["witness_tokens"] <= row["max_new_tokens"]:
            raise ValueError("invalid tokenizer capacity")


def _worker(connection, model_path, dataset):
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import platform
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        audits = audit_constraints(dataset, tokenizer)
        # All real requests are tokenized only for input-capacity audit; never inferred.
        for row in read_rows(Path(dataset) / "requests.jsonl"):
            ids = tokenizer.apply_chat_template(row["state"], tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if len(ids) > 4096:
                raise ValueError("input budget exceeded")
        tokenizer_seconds = time.perf_counter() - started
        load_start = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                                                   dtype=torch.bfloat16, device_map="cuda").eval()
        torch.cuda.synchronize()
        connection.send(("loaded", {"tokenizer_seconds": tokenizer_seconds,
                                   "model_load_seconds": time.perf_counter() - load_start,
                                   "load_seconds": time.perf_counter() - started,
                                   "python": platform.python_version(), "torch": torch.__version__,
                                   "transformers": transformers.__version__, "cuda": torch.version.cuda,
                                   "device": torch.cuda.get_device_name(0), "precision": "bfloat16",
                                   "constraint_audit": audits}))
        # Token IDs deliberately have no relationship to the public prompts.
        special = set(tokenizer.all_special_ids)
        token = next(i for i in range(model.config.vocab_size) if i not in special)
        class FiniteLogits(transformers.LogitsProcessor):
            def __call__(self, input_ids, scores):
                # Generation processors intentionally mask EOS with negative infinity.
                if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any():
                    raise ValueError("nonfinite model logits")
                return scores
        for index, (n_input, n_output, _) in enumerate(SMOKE):
            connection.send(("start", index))
            wall_start = time.perf_counter()
            cpu_ids = torch.full((1, n_input), token, dtype=torch.long)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            h2d_start = time.perf_counter()
            ids = cpu_ids.to("cuda")
            mask = torch.ones_like(ids)
            torch.cuda.synchronize()
            h2d = time.perf_counter() - h2d_start
            generation_start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                                           min_new_tokens=n_output, max_new_tokens=n_output, use_cache=True,
                                           logits_processor=[FiniteLogits()])
            torch.cuda.synchronize()
            generation = time.perf_counter() - generation_start
            output_count = int(generated.shape[1]) - n_input
            connection.send(("measurement", {"index": index, "status": "succeeded",
                            "input_tokens": n_input, "output_tokens": output_count,
                            "h2d_seconds": h2d, "generation_seconds": generation,
                            "wall_seconds": time.perf_counter() - wall_start,
                            "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "max_memory_reserved_bytes": torch.cuda.max_memory_reserved()}))
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", type(exc).__name__))
    finally:
        connection.close()


def execute(dataset, plan_path, model_path, output, *, context=None, clock=time.perf_counter):
    dataset, plan_path, model_path, output = map(Path, (dataset, plan_path, model_path, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, dataset)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("plan file serialization drift")
    identity = model_identity(model_path, REVISIONS["4b"])
    validate_model_identity(identity, "4b")
    if output.exists():
        raise ValueError("output already exists")
    output.mkdir(parents=True)
    result = {"version": VERSION, "plan_sha256": digest(plan), "plan_file_sha256": sha(plan_path),
              "model_identity": identity, "status": "running", "execution_ready": False,
              "measurements": [], "runtime": None, "quality_execution": False, "paid_api_calls": 0}
    atomic_json(output / "plan.json", plan)
    atomic_json(output / "feasibility.json", result)
    context = context or mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(child, str(model_path.resolve()), str(dataset)))
    started, current, request_start, worker_started = clock(), None, None, False
    try:
        process.start()
        worker_started = True
        child.close()
        while True:
            remaining = 180 - (clock() - started)
            if current is not None:
                remaining = min(remaining, SMOKE[current][2] - (clock() - request_start))
            if remaining <= 0 or not parent.poll(max(0, remaining)):
                result["status"] = "stopped_timeout"
                break
            try:
                kind, payload = parent.recv()
            except EOFError:
                kind, payload = "error", "WorkerExited"
            if kind == "loaded" and result["runtime"] is None and current is None:
                validate_runtime(payload, plan)
                result["runtime"] = payload
            elif kind == "start" and result["runtime"] is not None and current is None and type(payload) is int and payload == len(result["measurements"]) and payload < 5:
                current, request_start = payload, clock()
            elif kind == "measurement" and current is not None:
                validate_measurement(payload, current)
                if clock() - request_start > SMOKE[current][2]:
                    raise ValueError("smoke deadline exceeded")
                result["measurements"].append(payload)
                current = None
            elif kind == "done" and current is None and len(result["measurements"]) == 5:
                if clock() - started > 180:
                    raise ValueError("global smoke deadline exceeded")
                result["status"] = "completed"
                result["r_safe"] = min(row["output_tokens"] / row["generation_seconds"] for row in result["measurements"][1:])
                result["deadline_schedule"] = [{**row, "deadline_seconds": deadline(row["max_new_tokens"], result["r_safe"])} for row in plan["requests"]]
                # A benchmark execution plan is produced only after the frozen budget gate.
                result.update(budget_gate(result["deadline_schedule"], clock() - started, result["r_safe"]))
                break
            elif kind == "error":
                result["status"], result["error_type"] = "stopped_execution_error", payload
                break
            else:
                raise ValueError("worker protocol drift")
            atomic_json(output / "feasibility.json", result)
    except Exception as exc:
        result["status"], result["error_type"] = "stopped_execution_error", type(exc).__name__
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
        result["wall_seconds"] = clock() - started
        atomic_json(output / "feasibility.json", result)
    return result


def budget_gate(schedule, smoke_seconds, rate):
    if type(smoke_seconds) not in (int, float) or not math.isfinite(smoke_seconds) or smoke_seconds < 0:
        raise ValueError("invalid elapsed smoke time")
    if len(schedule) != 120 or any(row["deadline_seconds"] != deadline(row["max_new_tokens"], rate) for row in schedule):
        raise ValueError("deadline schedule drift")
    expected = smoke_seconds + sum(1.5 * row["max_new_tokens"] / rate + 1 for row in schedule) + 30
    ready = expected <= 900 and all(row["deadline_seconds"] <= 300 for row in schedule)
    return {"execution_ready": ready, "budget_gate": "passed" if ready else "reference_infeasible",
            "predicted_model_seconds": expected, "benchmark_actual_hard_cap_seconds": 900,
            "prediction_guarantees_completion": False}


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
        result = specification(args.dataset)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, result)
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires model-path and output")
        result = execute(args.dataset, args.plan, args.model_path, args.output)
    print(canonical(result))
