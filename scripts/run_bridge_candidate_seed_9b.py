#!/usr/bin/env python3
"""Run one local candidate on the frozen bridge seed with bounded cost."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from enterprise_router.bridge_seed_protocol import audit_frozen_seed, diagnose_output, _load


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--schemas", type=Path, required=True)
    parser.add_argument("--run-plan", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prerequisite-4b-run", type=Path, required=True)
    return parser.parse_args()


def decide_expansion(status: str, pass_count: int, semantic_failures: int,
                     semantic_failure_domain_count: int) -> str:
    """Apply frozen gates in safety/cost order after one candidate run."""
    if status != "completed":
        return "not_evaluable_incomplete_run"
    if pass_count <= 24:
        return "audit_difficulty_before_expansion"
    if pass_count >= 54 and semantic_failures <= 3:
        return "pause_expansion"
    if 25 <= pass_count <= 53 and semantic_failures >= 6 and semantic_failure_domain_count >= 2:
        return "run_9b_nonthinking"
    return "hold_for_protocol_review"


def validate_plan(plan: dict, manifest: dict) -> None:
    """Check frozen candidate and data agreement before model initialization."""
    if (plan["schema_version"] != "local-bridge-candidate-run-plan-v1"
            or plan["run_id"] != "bridge-seed-v1-l1-qwen35-9b-v1"
            or plan["status"] != "frozen_before_execution"
            or plan["candidate_config_id"] != "l1-qwen35-9b-bf16-nonthinking"
            or plan["prerequisite_4b_run_sha256"] != "c447002b5da1b53195e80816d2ea6804f33eb209770d99b7a76ace75003fc4cb"
            or plan["paid_api_calls"] != 0
            or manifest["schema_version"] != "bridge-seed-v1"
            or manifest["request_count"] != plan["request_count"]
            or plan["request_count"] != 60 or plan["repeat_count"] != 1):
        raise ValueError("run plan disagrees with bridge seed")
    generation, budget = plan["generation"], plan["budget"]
    if (plan["model_id"] != "Qwen/Qwen3.5-9B"
            or plan["model_revision"] != "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
            or plan["precision"] != "bfloat16"
            or generation["enable_thinking"] is not False
            or generation["max_input_tokens"] != 4096
            or generation["max_new_tokens"] != 128
            or generation["seed"] != 20260929
            or generation["do_sample"] is not True
            or generation["temperature"] != 0.7
            or generation["top_p"] != 0.8
            or generation["top_k"] != 20
            or generation["repetition_penalty"] != 1.0
            or budget["max_generated_tokens"] != 7680
            or budget["max_wall_seconds"] != 1200
            or budget["retry_count"] != 0):
        raise ValueError("frozen bridge candidate configuration mismatch")


def validate_4b_evidence(evidence: dict, plan: dict, seed_manifest_sha256: str) -> None:
    """Require the completed frozen 4B outcome gate on the identical seed."""
    prior = evidence.get("run_plan", {})
    verifications = evidence.get("verification_counts", {})
    diagnostics = evidence.get("diagnostic_counts", {})
    domains = evidence.get("semantic_failure_domains", {})
    passed = verifications.get("pass")
    semantic = diagnostics.get("semantic_mismatch")
    if (evidence.get("status") != "completed"
            or evidence.get("attempted") != 60 or evidence.get("completed") != 60
            or evidence.get("status_counts") != {"succeeded":60}
            or prior.get("run_id") != "bridge-seed-v1-l0-qwen35-4b-v1"
            or prior.get("candidate_config_id") != "l0-qwen35-4b-bf16-nonthinking"
            or prior.get("model_id") != "Qwen/Qwen3.5-4B"
            or prior.get("model_revision") != "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
            or evidence.get("seed_manifest_sha256") != seed_manifest_sha256
            or evidence.get("expansion_decision") != "run_9b_nonthinking"
            or type(passed) is not int or not 25 <= passed <= 53
            or type(semantic) is not int or not 6 <= semantic <= 60-passed
            or not isinstance(domains,dict) or len(domains)<2
            or any(type(count) is not int or count<=0 for count in domains.values())
            or sum(domains.values()) != semantic
            or any(domain not in {"state_arithmetic","constraint_selection","policy_resolution",
                                  "context_aggregation","clarification"} for domain in domains)
            or verifications.get("fail") != 60-passed
            or set(verifications) != {"pass","fail"}):
        raise ValueError("4B prerequisite evidence does not satisfy frozen expansion gate")


def load_4b_evidence(path: Path, plan: dict, seed_manifest_sha256: str) -> str:
    raw = path.read_bytes()
    evidence_sha256 = hashlib.sha256(raw).hexdigest()
    if evidence_sha256 != plan["prerequisite_4b_run_sha256"]:
        raise ValueError("4B prerequisite evidence hash drift")
    validate_4b_evidence(_load(raw.decode("utf-8")),plan,seed_manifest_sha256)
    return evidence_sha256


def validate_model_path(model_path: Path, plan: dict) -> dict:
    """Bind execution to the named local HF snapshot and hash small identity files."""
    resolved = model_path.resolve()
    if resolved.name != plan["model_revision"]:
        raise ValueError("model path does not match frozen revision")
    names = ("config.json", "tokenizer_config.json", "chat_template.jinja",
             "model.safetensors.index.json")
    missing = [name for name in names if not (resolved / name).is_file()]
    if missing:
        raise ValueError("model snapshot identity files missing")
    return {"resolved_path": str(resolved),
            "revision": resolved.name,
            "files": {name: hashlib.sha256((resolved / name).read_bytes()).hexdigest()
                      for name in names}}


def merge_peak_memory(current_allocated: int, current_reserved: int,
                      observed_allocated: int, observed_reserved: int) -> tuple[int, int]:
    """Keep run-level CUDA peaks when per-request counters are reset."""
    return max(current_allocated, observed_allocated), max(current_reserved, observed_reserved)


def main() -> None:
    config = parse_args()
    plan = json.loads(config.run_plan.read_text(encoding="utf-8"))
    seed_manifest = audit_frozen_seed(config.seed, config.schemas)
    validate_plan(plan, seed_manifest)
    seed_manifest_sha256 = hashlib.sha256((config.seed / "manifest.json").read_bytes()).hexdigest()
    prerequisite_4b_sha256 = load_4b_evidence(config.prerequisite_4b_run,plan,seed_manifest_sha256)
    model_identity = validate_model_path(config.model_path, plan)
    if config.output.exists() and any(config.output.iterdir()):
        raise ValueError("output directory must be empty")
    config.output.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(config.seed / "requests/train.jsonl") + read_jsonl(config.seed / "requests/validation.jsonl")
    verifiers = {row["verifier_id"]: row for row in read_jsonl(config.seed / "verifiers.jsonl")}
    generation = plan["generation"]
    tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=True)
    prepared = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["state"], tokenize=False, add_generation_prompt=True,
                                               enable_thinking=generation["enable_thinking"])
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        count = int(inputs["input_ids"].shape[1])
        if count > generation["max_input_tokens"]:
            raise ValueError(f"input token budget exceeded: {row['request_id']}={count}")
        prepared.append((row, inputs, count))

    started_unix = time.time()
    started = time.perf_counter()
    torch.manual_seed(generation["seed"])
    torch.cuda.manual_seed_all(generation["seed"])
    torch.cuda.reset_peak_memory_stats()
    load_started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(config.model_path, local_files_only=True,
                                                  dtype=torch.bfloat16, device_map="cuda").eval()
    torch.cuda.synchronize()
    run_peak_allocated = int(torch.cuda.max_memory_allocated())
    run_peak_reserved = int(torch.cuda.max_memory_reserved())
    metadata = {
        "schema_version": "local-bridge-candidate-run-v1",
        "run_plan": plan,
        "run_plan_sha256": hashlib.sha256(config.run_plan.read_bytes()).hexdigest(),
        "seed_manifest_sha256": seed_manifest_sha256,
        "prerequisite_4b_run_sha256": prerequisite_4b_sha256,
        "started_unix": started_unix,
        "runtime": {"hostname": platform.node(), "python": platform.python_version(),
                    "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                    "transformers": transformers.__version__, "device": torch.cuda.get_device_name(0),
                    "precision": "bfloat16", "load_seconds": time.perf_counter() - load_started},
        "tokenizer_preflight": {"request_count": len(prepared),
                                "maximum_tokens": max(item[2] for item in prepared),
                                "over_limit": 0},
        "model_identity": model_identity,
        "status": "running", "attempted": 0, "completed": 0,
    }
    atomic_json(config.output / "run.json", metadata)
    outcomes_path = config.output / "outcomes.jsonl"
    statuses, verifications, diagnostics, anomalies = Counter(), Counter(), Counter(), Counter()
    semantic_failure_domains = Counter()

    with outcomes_path.open("x", encoding="utf-8") as output:
        for index, (row, cpu_inputs, input_tokens) in enumerate(prepared):
            if time.perf_counter() - started >= plan["budget"]["max_wall_seconds"]:
                metadata["status"] = "stopped_wall_budget"
                break
            inputs = cpu_inputs.to("cuda")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            request_started = time.perf_counter()
            execution_status, error = "succeeded", None
            try:
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs, max_new_tokens=generation["max_new_tokens"],
                        do_sample=generation["do_sample"], temperature=generation["temperature"],
                        top_p=generation["top_p"], top_k=generation["top_k"],
                        repetition_penalty=generation["repetition_penalty"], use_cache=True)
                torch.cuda.synchronize()
                completion_ids = generated[0, input_tokens:]
                output_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
                eos = tokenizer.eos_token_id
                eos_ids = set(eos if isinstance(eos, list) else [eos])
                truncated = len(completion_ids) >= generation["max_new_tokens"] and (
                    not len(completion_ids) or int(completion_ids[-1]) not in eos_ids)
                finish_reason = "length" if truncated else "stop"
                verification = diagnose_output(output_text, verifiers[row["verifier_id"]], truncated=truncated)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                execution_status, error, output_text, completion_ids = "oom", type(exc).__name__, None, []
                truncated, finish_reason = False, "error"
                verification = {"status": "needs_review", "reason": "execution_oom", "diagnostic": "infrastructure"}
            except Exception as exc:
                execution_status, error, output_text, completion_ids = "execution_error", type(exc).__name__, None, []
                truncated, finish_reason = False, "error"
                verification = {"status": "needs_review", "reason": "execution_error", "diagnostic": "infrastructure"}
            elapsed = time.perf_counter() - request_started
            outcome = {
                "sequence_index": index, "request_id": row["request_id"],
                "request_sha256": canonical_hash(row), "split": row["split"],
                "domain": row["domain"], "family_id": row["family_id"],
                "candidate_config_id": plan["candidate_config_id"], "repeat_id": 0,
                "status": execution_status, "output": output_text, "finish_reason": finish_reason,
                "truncated": truncated, "error_type": error, "verification": verification,
                "usage": {"input_tokens": input_tokens, "output_tokens": len(completion_ids)},
                "timing": {"cold_start": index == 0, "time_to_first_token_ms": None,
                           "end_to_end_ms": elapsed * 1000},
                "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
            run_peak_allocated, run_peak_reserved = merge_peak_memory(
                run_peak_allocated, run_peak_reserved,
                outcome["max_memory_allocated_bytes"], outcome["max_memory_reserved_bytes"])
            output.write(json.dumps(outcome, ensure_ascii=False, sort_keys=True) + "\n")
            output.flush()
            metadata["attempted"] += 1
            if execution_status == "succeeded":
                metadata["completed"] += 1
            statuses[execution_status] += 1
            verifications[verification["status"]] += 1
            diagnostics[verification["diagnostic"]] += 1
            if verification["diagnostic"] == "semantic_mismatch":
                semantic_failure_domains[row["domain"]] += 1
            anomaly = "truncation" if truncated else execution_status if execution_status != "succeeded" else None
            if anomaly:
                anomalies[anomaly] += 1
            if index < 10 and any(count >= 2 for count in anomalies.values()):
                metadata["status"] = "stopped_early_anomaly"
                break
            if index >= 29 and sum(anomalies.values()) / metadata["attempted"] > 0.10:
                metadata["status"] = "stopped_anomaly_rate"
                break
            atomic_json(config.output / "run.json", metadata)

    if metadata["status"] == "running":
        metadata["status"] = "completed" if metadata["attempted"] == len(prepared) else "stopped"
    semantic_failures = diagnostics["semantic_mismatch"]
    expansion_decision = decide_expansion(metadata["status"], verifications["pass"],
                                          semantic_failures, len(semantic_failure_domains))
    metadata.update({"ended_unix": time.time(), "wall_seconds": time.perf_counter() - started,
                     "status_counts": dict(statuses), "verification_counts": dict(verifications),
                     "diagnostic_counts": dict(diagnostics), "anomaly_counts": dict(anomalies),
                     "semantic_failure_domains": dict(semantic_failure_domains),
                     "expansion_decision": expansion_decision,
                     "peak_memory_allocated_bytes": run_peak_allocated,
                     "peak_memory_reserved_bytes": run_peak_reserved,
                     "paid_api_calls": 0})
    atomic_json(config.output / "run.json", metadata)
    print(json.dumps({k: metadata[k] for k in ("status", "attempted", "completed", "wall_seconds",
                                               "verification_counts", "diagnostic_counts", "anomaly_counts",
                                               "semantic_failure_domains", "expansion_decision")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()


