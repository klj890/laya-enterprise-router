"""Outcome-blind, C=1 resident latency panel for frozen 4B/9B public requests."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

from . import paired_screen_next as nine
from . import public_screen_v2_feasibility as v2
from . import public_screen_v3_feasibility as v3
from . import public_screen_v4_batch_feasibility as v4f
from . import public_screen_v4_batch_quality as v4
from . import public_screen_v4b_batch_quality as v4b
from . import public_screen_v5_budget_feasibility_9b as v5
from .public_benchmark_protocol import canonical, read_rows, sha, strict_load
from .public_screen_runner import (MODEL_IDENTITIES, REVISIONS, atomic_json, digest,
                                   model_identity, score_response, validate_model_identity)

ROOT = Path(__file__).resolve().parents[2]
VERSION = "paired-serial-latency-v1"
GLOBAL_SECONDS = 900
REQUEST_SECONDS = 300
SCOPE = "local warm-resident C=1 tokenization+vLLM completion; excludes loading, scoring, network, and model switching"


def _key(row: dict, salt: str) -> str:
    return hashlib.sha256(f"{VERSION}|{salt}|{row['request_id']}".encode()).hexdigest()


def _choose_by_length(pool: list[dict], count: int, salt: str) -> list[dict]:
    """Pick one hash-ranked record per ordered input-length quantile."""
    ordered = sorted(pool, key=lambda row: (row["input_chars"], row["request_id"]))
    if len(ordered) < count:
        raise ValueError("insufficient source/length stratum")
    picks = []
    for bucket in range(count):
        lo, hi = bucket * len(ordered) // count, (bucket + 1) * len(ordered) // count
        picks.append(min(ordered[lo:hi], key=lambda row: _key(row, f"{salt}:{bucket}")))
    return picks


def blind_panel(requests: list[dict], caps: list[dict]) -> list[dict]:
    """Never inspect responses, scores, outcome paths, or model-specific timing."""
    if len(requests) != 120 or len(caps) != 120:
        raise ValueError("source request/cap count drift")
    annotated = []
    for index, (request, cap) in enumerate(zip(requests, caps)):
        state = request.get("state")
        if (not isinstance(state, list) or not state
                or any(not isinstance(turn.get("content"), str) for turn in state)
                or cap.get("sequence_index") != index
                or cap.get("request_id") != request.get("request_id")
                or type(cap.get("max_new_tokens")) is not int):
            raise ValueError("blind panel source binding drift")
        annotated.append({"sequence_index": index, "request_id": request["request_id"],
                          "request_sha256": digest(request), "source_id": request["source_id"],
                          "family_id": request["family_id"],
                          "input_chars": sum(len(turn["content"]) for turn in state),
                          "max_new_tokens": cap["max_new_tokens"]})
    selected = []
    for source in ("ifeval", "gsm8k", "bbh"):
        pool = [row for row in annotated if row["source_id"] == source]
        if len(pool) != 40:
            raise ValueError("source quota drift")
        cap_levels = sorted({row["max_new_tokens"] for row in pool}, reverse=True)
        if len(cap_levels) == 1:
            chosen = _choose_by_length(pool, 4, source)
        else:
            # The two rare highest-cap strata are represented even when their
            # input lengths are not extreme; low-cap rows cover short/long.
            high = min((row for row in pool if row["max_new_tokens"] == cap_levels[0]),
                       key=lambda row: _key(row, source + ":highest-cap"))
            second = min((row for row in pool if row["max_new_tokens"] == cap_levels[1]),
                         key=lambda row: _key(row, source + ":second-cap"))
            low_pool = [row for row in pool if row["max_new_tokens"] == cap_levels[-1]]
            chosen = [high, second, *_choose_by_length(low_pool, 2, source + ":low-cap")]
        selected.extend(chosen)
    if len(selected) != 12 or len({row["request_id"] for row in selected}) != 12:
        raise ValueError("panel selection incomplete")
    return sorted(selected, key=lambda row: (row["source_id"], row["sequence_index"]))


def code_hashes() -> dict[str, str]:
    names = ("src/enterprise_router/paired_serial_latency.py",
             "scripts/run_paired_serial_latency.py")
    return {**nine.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset: Path) -> dict:
    base = v4f.specification(dataset)
    requests = read_rows(Path(dataset) / "requests.jsonl")
    panel = blind_panel(requests, base["requests"])
    return {"version": VERSION, "split": "screening_dev", "request_count": 12,
            "selection": "per source four; highest and second-highest cap if distinct, then two low-cap length halves; otherwise four input-character-length quartiles; SHA256 tie choice",
            "selection_inputs": "requests, frozen cap, source and input character length only; no outcomes or scores",
            "panel": panel, "candidate_order": ["4b", "9b"],
            "model_identities": MODEL_IDENTITIES, "model_revisions": REVISIONS,
            "weight_sha256": {"4b": v3.WEIGHT_SHA256, "9b": v5.WEIGHT_SHA256},
            "data_hashes": base["data_hashes"], "manifest_sha256": base["manifest_sha256"],
            "code_hashes": code_hashes(), "precision": "bfloat16",
            "engine": {**base["engine"], "max_num_seqs": 1, "batch_size": 1,
                       "concurrency": 1, "disable_log_stats": False,
                       "timing_metrics": "RequestOutput.metrics.first_token_ts"},
            "generation": {"temperature": 0.0, "n": 1, "enable_thinking": False,
                           "max_input_tokens": 4096, "max_new_tokens": "original cap per panel row",
                           "seed": 20260930},
            "budget": {"global_seconds_including_preflight_load_warmup_and_scoring": GLOBAL_SECONDS,
                       "request_max_seconds": REQUEST_SECONDS, "retry_count": 0},
            "timing_scope": SCOPE, "paid_api_calls": 0}


def validate_plan(plan: dict, dataset: Path) -> None:
    if plan != specification(dataset):
        raise ValueError("serial panel plan drift")


def _admission(dataset: Path, four_evidence: Path, nine_evidence: Path,
               v5b_evidence: Path) -> dict[str, dict[str, str]]:
    # Selection above is outcome-blind. Admission is deliberately separate and
    # requires both complete quality runs before any serial inference starts.
    v5.prerequisite(four_evidence, dataset)
    nine.load_evidence(nine_evidence, dataset, four_evidence, v5b_evidence)
    return {
        "4b": {name: sha(Path(four_evidence) / name)
               for name in ("plan.json", "run.json", "outcomes.jsonl")},
        "9b": {name: sha(Path(nine_evidence) / name)
               for name in ("plan.json", "run.json", "outcomes.jsonl")},
    }


def _valid_timing(raw: dict) -> None:
    for name in ("ttft_ms", "total_ms", "tokenization_ms", "generation_ms"):
        value = raw.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid serial timing")
    if (not 0 < raw["ttft_ms"] <= raw["total_ms"] <= REQUEST_SECONDS * 1000
            or not 0 <= raw["tokenization_ms"] < raw["ttft_ms"]
            or not 0 < raw["generation_ms"] <= raw["total_ms"]):
        raise ValueError("invalid serial TTFT/total relationship")


def _first_token_ms(metrics, begun: float, tokenized: float, ended: float) -> float:
    """Use vLLM v0.30 engine-core monotonic timestamp, not an estimated TTFT."""
    stamp = getattr(metrics, "first_token_ts", None)
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not tokenized <= stamp <= ended):
        raise ValueError("serial TTFT unavailable or clock drift")
    return (stamp - begun) * 1000


def _llm_options(model_path: str) -> dict:
    """Offline LLM disables stats by default; TTFT requires this override."""
    return {"model": model_path, "dtype": "bfloat16", "tensor_parallel_size": 1,
            "max_model_len": 8192, "max_num_seqs": 1,
            "gpu_memory_utilization": 0.80,
            "enable_prefix_caching": False, "enforce_eager": True,
            "trust_remote_code": False, "seed": 20260930,
            "language_model_only": True, "generation_config": "vllm",
            "disable_log_stats": False}


def _worker(connection, model_path: str, dataset: str, plan: dict,
            candidate: str) -> None:
    try:
        os.setsid()
        connection.send(("group_ready", None))
        if (os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") != "0"
                or os.environ.get("CUDA_HOME") is not None or shutil.which("ninja") is None):
            raise ValueError("native sampler environment drift")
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
        audits = v2.audit_constraints(Path(dataset), tokenizer)
        requests = read_rows(Path(dataset) / "requests.jsonl")
        for item in plan["panel"]:
            ids = tokenizer.apply_chat_template(requests[item["sequence_index"]]["state"],
                                                tokenize=True, add_generation_prompt=True,
                                                enable_thinking=False, return_dict=False)
            v4b.token_ids(ids)
        tokenizer_seconds = time.perf_counter() - started
        load_started = time.perf_counter()
        llm = LLM(**_llm_options(model_path))
        connection.send(("loaded", {"candidate": candidate, "python": platform.python_version(),
                                    "torch": str(torch.__version__), "transformers": str(transformers.__version__),
                                    "vllm": str(vllm.__version__), "cuda": str(torch.version.cuda),
                                    "device": torch.cuda.get_device_name(0), "precision": "bfloat16",
                                    "sampler_environment": os.environ["VLLM_USE_FLASHINFER_SAMPLER"],
                                    "disable_log_stats": False,
                                    "tokenizer_seconds": tokenizer_seconds,
                                    "model_load_seconds": time.perf_counter() - load_started,
                                    "load_seconds": time.perf_counter() - started,
                                    "constraint_audit": audits}))
        config = json.loads((Path(model_path) / "config.json").read_text())
        vocab_size = config.get("text_config", config).get("vocab_size")
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("invalid vocabulary")
        special = set(tokenizer.all_special_ids)
        token = next(i for i in range(min(vocab_size, tokenizer.vocab_size)) if i not in special)
        warm_started = time.perf_counter()
        warm = llm.generate([{"prompt_token_ids": [token] * 64}],
                            sampling_params=SamplingParams(temperature=0.0, n=1,
                                                           max_tokens=16, min_tokens=16,
                                                           ignore_eos=True, detokenize=False,
                                                           seed=20260930), use_tqdm=False)
        warm_ended = time.perf_counter()
        if (len(warm) != 1 or len(warm[0].outputs) != 1
                or len(warm[0].outputs[0].token_ids) != 16):
            raise ValueError("TTFT unavailable in vLLM warmup")
        _first_token_ms(warm[0].metrics, warm_started, warm_started, warm_ended)
        connection.send(("warmed", {"candidate": candidate, "output_tokens": 16}))
        for item in plan["panel"]:
            index = item["sequence_index"]
            connection.send(("request_start", item["request_id"]))
            begun = time.perf_counter()
            ids = v4b.token_ids(tokenizer.apply_chat_template(
                requests[index]["state"], tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=False))
            tokenized = time.perf_counter()
            cap = item["max_new_tokens"]
            params = SamplingParams(temperature=0.0, n=1, max_tokens=cap, min_tokens=0,
                                    ignore_eos=False, detokenize=False, seed=20260930,
                                    watermarking=False, top_p=1.0, top_k=0,
                                    presence_penalty=0.0, frequency_penalty=0.0,
                                    repetition_penalty=1.0)
            generated = llm.generate([{"prompt_token_ids": ids}],
                                     sampling_params=params, use_tqdm=False)
            ended = time.perf_counter()
            if len(generated) != 1 or len(generated[0].outputs) != 1:
                raise ValueError("serial generation shape drift")
            output = generated[0].outputs[0]
            tokens = list(output.token_ids)
            if (not 0 <= len(tokens) <= cap
                    or any(type(value) is not int or not 0 <= value < vocab_size for value in tokens)
                    or str(output.finish_reason) not in ("stop", "length")):
                raise ValueError("serial generated tokens drift")
            payload = {"candidate": candidate, "request_id": item["request_id"],
                       "input_tokens": len(ids), "output_tokens": len(tokens),
                       "finish_reason": str(output.finish_reason),
                       "response": tokenizer.decode(tokens, skip_special_tokens=True),
                       "tokenization_ms": (tokenized - begun) * 1000,
                       "generation_ms": (ended - tokenized) * 1000,
                       "ttft_ms": _first_token_ms(generated[0].metrics, begun, tokenized, ended),
                       "total_ms": (ended - begun) * 1000}
            _valid_timing(payload)
            connection.send(("response", payload))
        connection.send(("done", candidate))
    except Exception as exc:
        connection.send(("error", {"type": type(exc).__name__, "message": str(exc)[:300]}))
    finally:
        connection.close()


def _score(raw: dict, item: dict, verifier: dict, dataset: Path) -> dict:
    if (raw.get("request_id") != item["request_id"]
            or raw.get("candidate") not in ("4b", "9b")
            or type(raw.get("input_tokens")) is not int
            or not 0 < raw["input_tokens"] <= 4096
            or type(raw.get("output_tokens")) is not int
            or not 0 <= raw["output_tokens"] <= item["max_new_tokens"]
            or raw.get("finish_reason") not in ("stop", "length")
            or type(raw.get("response")) is not str):
        raise ValueError("serial response shape drift")
    _valid_timing(raw)
    truncated = raw["finish_reason"] == "length"
    score = score_response(verifier, raw["response"], dataset, truncated=truncated)
    if score["scorer_error"] is not None:
        raise ValueError("serial strict scorer error")
    return {"candidate": raw["candidate"], "request_id": item["request_id"],
            "request_sha256": item["request_sha256"], "sequence_index": item["sequence_index"],
            "source_id": item["source_id"], "family_id": item["family_id"],
            "split": "screening_dev", "status": "succeeded", "repeat_id": 0,
            "response": raw["response"], "finish_reason": raw["finish_reason"],
            "truncated": truncated, "error_type": None,
            "usage": {"input_tokens": raw["input_tokens"],
                      "output_tokens": raw["output_tokens"]},
            "timing": {"ttft_ms": raw["ttft_ms"], "total_ms": raw["total_ms"],
                       "tokenization_ms": raw["tokenization_ms"],
                       "generation_ms": raw["generation_ms"], "scope": SCOPE}, **score}


def _runtime_valid(runtime: dict, candidate: str, dataset: Path) -> None:
    if (not isinstance(runtime, dict) or runtime.get("candidate") != candidate
            or runtime.get("vllm") != v3.ENGINE_VERSION
            or runtime.get("sampler_environment") != "0"
            or runtime.get("disable_log_stats") is not False):
        raise ValueError("serial runtime drift")
    v2.validate_runtime({key: value for key, value in runtime.items()
                         if key not in ("candidate", "vllm", "sampler_environment", "disable_log_stats")},
                        {"constraint_audit": v2.specification(dataset)["constraint_audit"]})


def execute(dataset, plan_path, four_model, nine_model, four_evidence,
            nine_evidence, v5b_evidence, output, *, context_factory=None,
            clock=time.perf_counter) -> dict:
    started = clock()
    dataset, plan_path, four_model, nine_model, four_evidence, nine_evidence, v5b_evidence, output = map(
        Path, (dataset, plan_path, four_model, nine_model, four_evidence,
               nine_evidence, v5b_evidence, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, dataset)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("serial plan serialization drift")
    admission = _admission(dataset, four_evidence, nine_evidence, v5b_evidence)
    model_paths = {"4b": four_model, "9b": nine_model}
    identities = {}
    weights = {}
    for candidate, path in model_paths.items():
        identities[candidate] = model_identity(path, REVISIONS[candidate])
        validate_model_identity(identities[candidate], candidate)
        weights[candidate] = (v3.weight_identity(path) if candidate == "4b"
                              else v5.weight_identity(path))
    if output.exists():
        raise ValueError("output already exists")
    output.mkdir(parents=True)
    result = {"version": VERSION, "status": "running", "attempted": 0,
              "completed": 0, "runtime": {}, "warmed": [], "paid_api_calls": 0,
              "plan_sha256": digest(plan), "plan_file_sha256": sha(plan_path),
              "admission_evidence_hashes": admission, "model_identities": identities,
              "weight_sha256": weights, "timing_scope": SCOPE}
    atomic_json(output / "plan.json", plan)
    v4._atomic_rows(output / "outcomes.jsonl", [])
    atomic_json(output / "run.json", result)
    verifiers = read_rows(dataset / "verifiers.jsonl")
    rows = []
    try:
        for candidate in ("4b", "9b"):
            if clock() - started >= GLOBAL_SECONDS:
                result["status"] = "stopped_timeout"
                break
            context = (context_factory(candidate) if context_factory is not None
                       else mp.get_context("spawn"))
            parent, child = context.Pipe(duplex=False)
            process = context.Process(target=_worker,
                                      args=(child, str(model_paths[candidate].resolve()),
                                            str(dataset.resolve()), plan, candidate))
            current = None
            group_ready = False
            try:
                process.start()
                child.close()
                while True:
                    remaining = GLOBAL_SECONDS - (clock() - started)
                    if current is not None:
                        remaining = min(remaining, REQUEST_SECONDS - (clock() - current[1]))
                    if remaining <= 0 or not parent.poll(max(0, remaining)):
                        result["status"] = "stopped_timeout"
                        break
                    try:
                        kind, payload = parent.recv()
                    except EOFError:
                        kind, payload = "error", {"type": "WorkerExited", "message": "pipe closed"}
                    if kind == "group_ready" and not group_ready:
                        group_ready = True
                    elif kind == "loaded" and group_ready and candidate not in result["runtime"]:
                        _runtime_valid(payload, candidate, dataset)
                        result["runtime"][candidate] = payload
                    elif kind == "warmed" and candidate in result["runtime"] and payload == {"candidate": candidate, "output_tokens": 16}:
                        result["warmed"].append(candidate)
                    elif kind == "request_start" and candidate in result["warmed"] and current is None:
                        index = result["completed"] % 12
                        if (candidate == "9b" and result["completed"] < 12
                                or payload != plan["panel"][index]["request_id"]):
                            raise ValueError("serial request order drift")
                        current = (index, clock())
                        result["attempted"] += 1
                    elif kind == "response" and current is not None:
                        index = current[0]
                        if (clock() - current[1] > REQUEST_SECONDS
                                or payload.get("candidate") != candidate):
                            raise ValueError("serial request deadline/candidate drift")
                        row = _score(payload, plan["panel"][index],
                                     verifiers[plan["panel"][index]["sequence_index"]], dataset)
                        rows.append(row)
                        v4._atomic_rows(output / "outcomes.jsonl", rows)
                        result["completed"] = len(rows)
                        result["outcomes_sha256"] = sha(output / "outcomes.jsonl")
                        current = None
                    elif kind == "done" and current is None and payload == candidate:
                        expected = 12 if candidate == "4b" else 24
                        if result["completed"] != expected:
                            raise ValueError("serial candidate incomplete")
                        break
                    elif kind == "error":
                        result["status"], result["error"] = "stopped_execution_error", payload
                        break
                    else:
                        raise ValueError("serial worker protocol drift")
                    atomic_json(output / "run.json", result)
            finally:
                nine._terminate(process, group_ready)
                child.close()
                parent.close()
            if result["status"] != "running":
                break
        if result["status"] == "running":
            result["status"] = "completed" if len(rows) == 24 else "stopped_execution_error"
    except Exception as exc:
        result["status"], result["error"] = "stopped_execution_error", {
            "type": type(exc).__name__, "message": str(exc)[:300]}
    finally:
        result["wall_seconds"] = clock() - started
        result["outcomes_sha256"] = sha(output / "outcomes.jsonl")
        atomic_json(output / "run.json", result)
    return result


def load_evidence(directory: Path, dataset: Path, four_evidence: Path,
                  nine_evidence: Path, v5b_evidence: Path) -> tuple[dict, list[dict]]:
    directory = Path(directory)
    if (directory.is_symlink() or {p.name for p in directory.iterdir()} !=
            {"plan.json", "run.json", "outcomes.jsonl"}
            or any(p.is_symlink() for p in directory.iterdir())):
        raise ValueError("serial evidence artifact drift")
    plan = strict_load((directory / "plan.json").read_text())
    validate_plan(plan, dataset)
    admission = _admission(dataset, four_evidence, nine_evidence, v5b_evidence)
    run = strict_load((directory / "run.json").read_text())
    rows = read_rows(directory / "outcomes.jsonl")
    if (run.get("version") != VERSION or run.get("status") != "completed"
            or run.get("attempted") != 24 or run.get("completed") != 24
            or run.get("paid_api_calls") != 0 or len(rows) != 24
            or run.get("plan_sha256") != digest(plan)
            or run.get("plan_file_sha256") != sha(directory / "plan.json")
            or run.get("outcomes_sha256") != sha(directory / "outcomes.jsonl")
            or run.get("admission_evidence_hashes") != admission
            or run.get("model_identities") != MODEL_IDENTITIES
            or run.get("weight_sha256") != plan["weight_sha256"]
            or run.get("warmed") != ["4b", "9b"]
            or run.get("timing_scope") != SCOPE
            or type(run.get("wall_seconds")) not in (int, float)
            or not 0 < run["wall_seconds"] <= GLOBAL_SECONDS):
        raise ValueError("incomplete/corrupt serial run")
    for candidate in ("4b", "9b"):
        _runtime_valid(run.get("runtime", {}).get(candidate), candidate, dataset)
    verifiers = read_rows(Path(dataset) / "verifiers.jsonl")
    for index, row in enumerate(rows):
        candidate = ("4b", "9b")[index // 12]
        item = plan["panel"][index % 12]
        raw = {"candidate": candidate, "request_id": item["request_id"],
               "response": row.get("response"), "input_tokens": row.get("usage", {}).get("input_tokens"),
               "output_tokens": row.get("usage", {}).get("output_tokens"),
               "finish_reason": row.get("finish_reason"),
               **{key: row.get("timing", {}).get(key) for key in
                  ("ttft_ms", "total_ms", "tokenization_ms", "generation_ms")}}
        expected = _score(raw, item, verifiers[item["sequence_index"]], dataset)
        if row != expected:
            raise ValueError("serial response/score/timing drift")
    return run, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--four-model", type=Path)
    parser.add_argument("--nine-model", type=Path)
    parser.add_argument("--four-evidence", type=Path)
    parser.add_argument("--nine-evidence", type=Path)
    parser.add_argument("--v5b-evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze_plan:
        if args.plan.exists():
            raise ValueError("plan already exists")
        result = specification(args.dataset)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, result)
    else:
        if any(value is None for value in (args.four_model, args.nine_model,
                 args.four_evidence, args.nine_evidence, args.v5b_evidence, args.output)):
            parser.error("execution requires both models, all evidence, and output")
        result = execute(args.dataset, args.plan, args.four_model, args.nine_model,
                         args.four_evidence, args.nine_evidence, args.v5b_evidence, args.output)
    print(canonical(result))
