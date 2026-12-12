#!/usr/bin/env python3
"""Train-only thinking probe. Run under `timeout 750s` as CUDA-stall backstop."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import signal
import time

from enterprise_router.hard_seed_protocol import audit_frozen_seed, diagnose_output


class ProbeTimeout(TimeoutError):
    pass


@contextmanager
def deadline(seconds):
    """POSIX alarm interrupts Python; outer timeout covers uninterruptible CUDA."""
    def expired(signum, frame):
        raise ProbeTimeout("probe deadline exceeded")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def split_completion(text, *, opening_in_prompt=False, truncated=False):
    """Accept one explicit reasoning span; never recover JSON heuristically."""
    if truncated:
        return {"status": "needs_review", "reason": "generation_truncated"}
    if text.count("</think>") != 1:
        return {"status": "needs_review", "reason": "missing_or_multiple_closing_marker"}
    if opening_in_prompt:
        if "<think>" in text:
            return {"status": "needs_review", "reason": "unexpected_opening_marker"}
        body = text
    else:
        if not text.startswith("<think>") or text.count("<think>") != 1:
            return {"status": "needs_review", "reason": "malformed_opening_marker"}
        body = text[len("<think>"):]
    reasoning, final = body.split("</think>")
    if "<think" in reasoning or "</think" in reasoning or "<think" in final or "</think" in final:
        return {"status": "needs_review", "reason": "malformed_marker"}
    if not final.strip():
        return {"status": "needs_review", "reason": "empty_final"}
    return {"status": "parsed", "reasoning": reasoning, "final": final,
            "reasoning_start": 0 if opening_in_prompt else len("<think>"),
            "reasoning_end": text.index("</think>"),
            "final_start": text.index("</think>") + len("</think>")}


def score_completion(text, verifier, *, opening_in_prompt=False, truncated=False):
    parsed = split_completion(text, opening_in_prompt=opening_in_prompt, truncated=truncated)
    if parsed["status"] != "parsed":
        return parsed, {"status": "needs_review", "reason": parsed["reason"],
                        "diagnostic": "truncation" if truncated else "thinking_protocol"}
    return parsed, diagnose_output(parsed["final"], verifier)


def marker_token_ids(tokenizer):
    """Derive and validate the frozen template's single-token boundaries."""
    result = {}
    for name, marker in (("opening", "<think>"), ("closing", "</think>")):
        ids = tokenizer(marker, add_special_tokens=False)["input_ids"]
        if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=False) != marker:
            raise ValueError(f"thinking {name} marker is not one exact tokenizer token")
        result[name] = ids[0]
    return result


def select_rows(rows, plan):
    ids = plan["request_ids"]
    if not ids or len(ids) != len(set(ids)) or len(ids) != plan["request_count"]:
        raise ValueError("request ids must be explicit, unique and match count")
    available = {row["request_id"]: row for row in rows if row["split"] == "train"}
    if any(request_id not in available for request_id in ids):
        raise ValueError("probe may read selected train requests only")
    generation, budget = plan["generation"], plan["budget"]
    if generation["enable_thinking"] is not True or not 1 <= generation["max_new_tokens"] <= 2048:
        raise ValueError("thinking must be enabled with at most 2048 generated tokens")
    if not 0 < budget["max_wall_seconds"] <= 720 or not 0 < budget["per_request_timeout_seconds"] <= 120:
        raise ValueError("wall/request timeout budgets exceed hard limits")
    if budget["retry_count"] != 0 or plan["repeat_count"] != 1:
        raise ValueError("retries and repeats are forbidden")
    return [available[request_id] for request_id in ids]


def token_counts(tokenizer, text, token_ids, parsed, eos_ids):
    """Count spans only when offsets reproduce exact generated token IDs."""
    empty = {"reasoning_tokens": None, "final_tokens": None, "span_count_method": "unavailable"}
    if parsed["status"] != "parsed":
        return empty
    ids = list(token_ids)
    while ids and ids[-1] in eos_ids:
        ids.pop()
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] != ids:
            return empty
        spans = [(parsed["reasoning_start"], parsed["reasoning_end"]), (parsed["final_start"], len(text))]
        counts = []
        for start, end in spans:
            offsets = encoded["offset_mapping"]
            if any(left < start < right or left < end < right for left, right in offsets):
                return empty
            counts.append(sum(start <= left < right <= end for left, right in offsets))
        return {"reasoning_tokens": counts[0], "final_tokens": counts[1],
                "span_count_method": "exact_generated_ids_and_offsets"}
    except (ValueError, NotImplementedError, KeyError):
        return empty


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("seed", "schemas", "run-plan", "model-path", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    config = parser.parse_args()
    plan = json.loads(config.run_plan.read_text())
    audit_frozen_seed(config.seed, config.schemas)
    rows = select_rows(read_jsonl(config.seed / "requests/train.jsonl"), plan)
    verifiers = {row["verifier_id"]: row for row in read_jsonl(config.seed / "verifiers.jsonl")}
    if config.output.exists() and any(config.output.iterdir()):
        raise ValueError("output must be empty")
    config.output.mkdir(parents=True, exist_ok=True)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    started = time.perf_counter()
    metadata = {"schema_version": "hard-thinking-probe-v1", "run_plan": plan,
                "run_plan_sha256": hashlib.sha256(config.run_plan.read_bytes()).hexdigest(),
                "seed_manifest_sha256": hashlib.sha256((config.seed / "manifest.json").read_bytes()).hexdigest(),
                "started_unix": time.time(), "status": "initializing", "attempted": 0,
                "scope": "selected_synthetic_train_only", "paid_api_calls": 0,
                "timeout_guard": "POSIX per-request alarm plus required outer timeout 750s",
                "runtime": {"hostname": platform.node(), "python": platform.python_version(),
                            "torch": torch.__version__, "transformers": transformers.__version__,
                            "torch_cuda": torch.version.cuda, "precision": "bfloat16"}}
    atomic_json(config.output / "run.json", metadata)
    diagnostics = Counter()
    peak_allocated = peak_reserved = 0
    generation, budget = plan["generation"], plan["budget"]
    try:
        with deadline(budget["max_wall_seconds"]):
            tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=True)
            marker_ids = marker_token_ids(tokenizer)
            prepared = []
            for row in rows:
                prompt = tokenizer.apply_chat_template(row["state"], tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=True)
                opening = prompt.rstrip().endswith("<think>")
                inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                count = int(inputs["input_ids"].shape[1])
                if count > generation["max_input_tokens"]:
                    raise ValueError("input token budget exceeded")
                prepared.append((row, inputs, count, opening))
            torch.manual_seed(generation["seed"])
            torch.cuda.manual_seed_all(generation["seed"])
            load_started = time.perf_counter()
            model = AutoModelForCausalLM.from_pretrained(config.model_path, local_files_only=True,
                                                        dtype=torch.bfloat16, device_map="cuda").eval()
            torch.cuda.synchronize()
            metadata["runtime"].update(device=torch.cuda.get_device_name(0), load_seconds=time.perf_counter()-load_started)
        metadata["status"] = "running"
        with (config.output / "outcomes.jsonl").open("x") as output:
            for index, (row, cpu_inputs, count, opening) in enumerate(prepared):
                remaining = budget["max_wall_seconds"] - (time.perf_counter() - started)
                if remaining <= 0:
                    metadata["status"] = "stopped_wall_budget"
                    break
                request_started = time.perf_counter()
                outcome = {"request_id": row["request_id"], "split": "train", "sequence_index": index,
                           "family_id": row["family_id"], "domain": row["domain"],
                           "request_sha256": hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                                            separators=(",", ":")).encode()).hexdigest(),
                           "candidate_config_id": plan["candidate_config_id"], "repeat_id": 0,
                           "opening_in_prompt": opening, "status": "succeeded", "raw_completion": None,
                           "decoded_completion": None, "truncated": False, "error_type": None,
                           "usage": {"input_tokens": count, "output_tokens": 0}}
                try:
                    with deadline(min(remaining, budget["per_request_timeout_seconds"])):
                        torch.cuda.reset_peak_memory_stats()
                        inputs = cpu_inputs.to("cuda")
                        with torch.inference_mode():
                            generated = model.generate(**inputs, max_new_tokens=generation["max_new_tokens"],
                                do_sample=generation["do_sample"], temperature=generation["temperature"],
                                top_p=generation["top_p"], top_k=generation["top_k"],
                                repetition_penalty=generation["repetition_penalty"], use_cache=True)
                        torch.cuda.synchronize()
                        ids = generated[0, count:].tolist()
                        raw = tokenizer.decode(ids, skip_special_tokens=False)
                        text = tokenizer.decode(ids, skip_special_tokens=True)
                        eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
                        eos_ids = set(eos if isinstance(eos, list) else [eos])
                        truncated = len(ids) >= generation["max_new_tokens"] and (not ids or ids[-1] not in eos_ids)
                        closing_count = ids.count(marker_ids["closing"])
                        opening_count = ids.count(marker_ids["opening"])
                        if opening_count or closing_count != 1:
                            if truncated and closing_count == 0:
                                reason, diagnostic = "reasoning_truncated", "truncation"
                            else:
                                reason, diagnostic = "malformed_reasoning_boundary", "thinking_protocol"
                            parsed = {"status": "needs_review", "reason": reason,
                                      "opening_marker_tokens": opening_count,
                                      "closing_marker_tokens": closing_count}
                            verification = {"status": "needs_review", "reason": reason,
                                            "diagnostic": diagnostic}
                        elif truncated:
                            parsed = {"status": "needs_review", "reason": "final_truncated",
                                      "opening_marker_tokens": opening_count,
                                      "closing_marker_tokens": closing_count}
                            verification = {"status": "needs_review", "reason": "final_truncated",
                                            "diagnostic": "truncation"}
                        else:
                            parsed, verification = score_completion(
                                text, verifiers[row["verifier_id"]], opening_in_prompt=opening)
                        outcome.update(raw_completion=raw, decoded_completion=text, completion_token_ids=ids,
                                       truncated=truncated, finish_reason="length" if truncated else "stop",
                                       parsed=parsed, verification=verification)
                        outcome["usage"].update(output_tokens=len(ids), **token_counts(tokenizer, text, ids, parsed, eos_ids))
                        allocated, reserved = int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
                        peak_allocated, peak_reserved = max(peak_allocated, allocated), max(peak_reserved, reserved)
                        outcome.update(max_memory_allocated_bytes=allocated, max_memory_reserved_bytes=reserved)
                except (ProbeTimeout, torch.cuda.OutOfMemoryError) as exc:
                    kind = "timeout" if isinstance(exc, ProbeTimeout) else "oom"
                    outcome.update(status=kind, error_type=type(exc).__name__, finish_reason="error",
                                   verification={"status": "needs_review", "reason": "execution_" + kind, "diagnostic": "infrastructure"})
                    metadata["status"] = "stopped_" + kind
                except Exception as exc:
                    outcome.update(status="execution_error", error_type=type(exc).__name__, finish_reason="error",
                                   verification={"status": "needs_review", "reason": "execution_error", "diagnostic": "infrastructure"})
                    metadata["status"] = "stopped_execution_error"
                outcome["timing"] = {"cold_start": index == 0, "time_to_first_token_ms": None,
                                     "end_to_end_ms": (time.perf_counter()-request_started)*1000}
                output.write(json.dumps(outcome, ensure_ascii=False) + "\n")
                output.flush()
                metadata["attempted"] += 1
                diagnostics[outcome["verification"]["diagnostic"]] += 1
                if diagnostics["truncation"] >= 2:
                    metadata["status"] = "stopped_two_truncations"
                if diagnostics["thinking_protocol"] >= 2:
                    metadata["status"] = "stopped_two_malformed_boundaries"
                metadata["diagnostic_counts"] = dict(diagnostics)
                atomic_json(config.output / "run.json", metadata)
                if metadata["status"] != "running":
                    break
        if metadata["status"] == "running":
            metadata["status"] = "completed"
    except ProbeTimeout:
        metadata["status"] = "stopped_initialization_timeout"
    except Exception as exc:
        metadata.update(status="initialization_error", error_type=type(exc).__name__)
        raise
    finally:
        metadata.update(ended_unix=time.time(), wall_seconds=time.perf_counter()-started,
                        peak_memory_allocated_bytes=peak_allocated, peak_memory_reserved_bytes=peak_reserved)
        atomic_json(config.output / "run.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
