#!/usr/bin/env python3
"""Run a bounded, local-only candidate smoke and write auditable evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_smoke(path: Path, maximum: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len(rows) > maximum:
        raise ValueError(f"smoke input must contain 1..{maximum} rows")
    if any(row.get("split") != "train" for row in rows):
        raise ValueError("operational smoke is restricted to train rows")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--transformers-commit", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this A100 smoke")
    rows = read_smoke(args.input, args.max_rows)
    torch.manual_seed(20260929)
    torch.cuda.manual_seed_all(20260929)
    torch.cuda.reset_peak_memory_stats()

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    load_peak_allocated = torch.cuda.max_memory_allocated()
    load_peak_reserved = torch.cuda.max_memory_reserved()

    results = []
    for index, row in enumerate(rows):
        prompt_text = tokenizer.apply_chat_template(
            row["state"], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                repetition_penalty=1.0,
                use_cache=True,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        completion_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        output_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
        results.append({
            "request_id": row["request_id"],
            "sequence_index": index,
            "timing_class": "first_generation_after_load" if index == 0 else "warm_resident_generation",
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "output_tokens": int(completion_ids.shape[0]),
            "end_to_end_seconds": elapsed,
            "tokens_per_second": float(completion_ids.shape[0] / elapsed),
            "ttft_seconds": None,
            "ttft_note": "not_measured_non_streaming_transformers_generate",
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "output_text": output_text,
        })

    device = torch.cuda.get_device_properties(0)
    evidence = {
        "schema_version": "local-candidate-operational-smoke-v1",
        "evidence_scope": "operational_smoke_not_formal_outcomes",
        "paid_api_calls": 0,
        "request_split": "train_only",
        "request_count": len(results),
        "input_path": str(args.input),
        "input_sha256": sha256_file(args.input),
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "model_path": str(args.model_path),
        "transformers_commit": args.transformers_commit,
        "effective_generation": {
            "enable_thinking": False,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "repetition_penalty": 1.0,
            "presence_penalty": None,
            "presence_penalty_note": "not_supported_by_transformers_generate_without_custom_logits_processor",
        },
        "runtime": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "device_name": device.name,
            "device_total_memory_bytes": int(device.total_memory),
            "precision": "bfloat16",
            "language_model_only": True,
            "load_seconds": load_seconds,
            "load_peak_memory_allocated_bytes": int(load_peak_allocated),
            "load_peak_memory_reserved_bytes": int(load_peak_reserved),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "request_count": len(results),
        "load_seconds": load_seconds,
        "mean_generation_seconds": sum(r["end_to_end_seconds"] for r in results) / len(results),
        "peak_memory_reserved_bytes": max(r["max_memory_reserved_bytes"] for r in results),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
