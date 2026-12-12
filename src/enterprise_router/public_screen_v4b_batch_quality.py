"""Versioned 4B quality rerun with strict Transformers BatchEncoding token extraction."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import time

from . import public_screen_v2_feasibility as v2
from . import public_screen_v3_feasibility as v3
from . import public_screen_v4_batch_quality as v4
from .public_benchmark_protocol import canonical, read_rows, sha
from .public_screen_runner import atomic_json


VERSION = "public-screen-v4b-batch8-4b-quality"
ROOT = Path(__file__).resolve().parents[2]


def token_ids(ids) -> list[int]:
    """Require a bare token list, never BatchEncoding's mapping length."""
    if (type(ids) is not list or not 0 < len(ids) <= 4096
            or any(type(item) is not int or item < 0 for item in ids)):
        raise ValueError("invalid tokenizer input_ids")
    return ids


def code_hashes() -> dict[str, str]:
    names = ("src/enterprise_router/public_screen_v4b_batch_quality.py",
             "scripts/run_public_screen_v4b_batch_quality.py")
    return {**v4.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset: Path, evidence: Path) -> dict:
    base = v4.specification(dataset, evidence)
    return {**base, "version": VERSION, "code_hashes": code_hashes(),
            "tokenization_contract": "apply_chat_template(return_dict=False) list[int]; 1..4096; all 120 original requests",
            "feasibility_caveat": "v4 synthetic throughput valid; v4 request-length audit counted BatchEncoding keys and is superseded here"}


def validate_plan(plan: dict, dataset: Path, evidence: Path) -> None:
    if plan != specification(dataset, evidence):
        raise ValueError("frozen v4b quality plan drift")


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
            encoded = tokenizer.apply_chat_template(row["state"], tokenize=True,
                                                    add_generation_prompt=True,
                                                    enable_thinking=False,
                                                    return_dict=False)
            prepared.append(token_ids(encoded))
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
                                    "constraint_audit": audits,
                                    "input_token_min": min(map(len, prepared)),
                                    "input_token_max": max(map(len, prepared))}))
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


@contextmanager
def _versioned_execution():
    """Reuse the frozen parent watchdog/scorer without modifying its old source."""
    original = v4.validate_plan, v4._worker, v4.VERSION
    try:
        v4.validate_plan = validate_plan
        v4._worker = _worker
        v4.VERSION = VERSION
        yield
    finally:
        v4.validate_plan, v4._worker, v4.VERSION = original


def execute(dataset, plan_path, model_path, evidence, output) -> dict:
    with _versioned_execution():
        return v4.execute(dataset, plan_path, model_path, evidence, output)


def load_evidence(directory, dataset, feasibility):
    with _versioned_execution():
        return v4.load_evidence(directory, dataset, feasibility)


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
        result = specification(args.dataset, args.feasibility_evidence)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, result)
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires model-path and output")
        result = execute(args.dataset, args.plan, args.model_path,
                         args.feasibility_evidence, args.output)
    print(canonical(result))
