"""Measure native Qwen chat-template inputs for the frozen synthetic panel."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

from enterprise_router.candidate_data import audit_requests
from enterprise_router.candidate_dataset import file_hash, read_jsonl
from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.public_screen_runner import MODEL_IDENTITIES, REVISIONS, digest


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/candidate-router-v1/candidate-target-development-v1"
CAP = 8192
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
ARMS = (("4b", False, 2048), ("9b", False, 2048), ("9b", True, 8192))


def tokenizer_assets(model, folder):
    expected = {name: sha for name, sha in MODEL_IDENTITIES[model].items()
                if name != "model.safetensors.index.json"}
    expected["tokenizer.json"] = TOKENIZER_SHA256
    if set(path.name for path in folder.iterdir()) != expected.keys():
        raise ValueError(f"Expected a tokenizer-only directory for Qwen {model}")
    if any(file_hash(folder / name) != sha for name, sha in expected.items()):
        raise ValueError(f"Frozen tokenizer or template files differ for Qwen {model}")
    return expected


def panel_rows():
    manifest = json.loads((PANEL / "manifest.json").read_text(encoding="utf-8"))
    files = ("requests/train.jsonl", "requests/validation.jsonl", "answerability.jsonl")
    if any(file_hash(PANEL / name) != manifest["file_sha256"][name] for name in files):
        raise ValueError("Frozen panel inputs differ")
    requests = [row for name in files[:2] for row in read_jsonl(PANEL / name)]
    categories = {row["request_id"]: row["quota_category"] for row in read_jsonl(PANEL / files[-1])}
    observed = audit_requests(requests)
    if observed["split_counts"] != manifest["split_counts"] or categories.keys() != {row["request_id"] for row in requests}:
        raise ValueError("Panel identities or split counts differ")
    return requests, categories


def measured_arm(tokenizer, rows, categories, *, thinking, draft_output_cap):
    lengths = []
    by_slice = defaultdict(list)
    for row in rows:
        conversations = row["state"]
        arguments = {"add_generation_prompt": True, "enable_thinking": thinking}
        prompt = tokenizer.apply_chat_template(conversations, tokenize=False, **arguments)
        encoded = tokenizer.apply_chat_template(conversations, tokenize=True, return_dict=True, **arguments)
        tokens = encoded["input_ids"]
        if tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"] != tokens:
            raise ValueError(f"Rendered prompt and native input tokenization differ for {row['request_id']}")
        if any(turn["content"] not in prompt for turn in conversations):
            raise ValueError(f"Conversation content omitted from prompt for {row['request_id']}")
        count = len(tokens)
        lengths.append({"request_id": row["request_id"], "token_count": count, "request_sha256": digest(row),
                        "token_ids_sha256": digest(tokens)})
        by_slice[f"split/{row['split']}"].append(count)
        category = categories[row["request_id"]]
        by_slice[f"quota/{category}"].append(count)
    values = [row["token_count"] for row in lengths]
    return {"enable_thinking": thinking, "draft_output_cap": draft_output_cap, "requests": len(lengths),
            "max_input_tokens": max(values), "over_input_limit": sum(value > CAP for value in values),
            "max_input_plus_draft_output": max(values) + draft_output_cap,
            "by_slice": {name: {"count": len(counts), "min": min(counts),
                                "p95": nearest_rank_percentile(counts, .95), "max": max(counts)}
                         for name, counts in sorted(by_slice.items())},
            "request_token_evidence_sha256": digest(lengths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-4b", type=Path, required=True)
    parser.add_argument("--qwen-9b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    from transformers import AutoTokenizer

    rows, categories = panel_rows()
    started = perf_counter()
    folders = {"4b": args.qwen_4b, "9b": args.qwen_9b}
    inputs = {model: tokenizer_assets(model, path) for model, path in folders.items()}
    tokenizers = {model: AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
                  for model, path in folders.items()}
    arms = {f"qwen-{model}-{'thinking' if thinking else 'nonthinking'}":
            measured_arm(tokenizers[model], rows, categories, thinking=thinking, draft_output_cap=cap)
            for model, thinking, cap in ARMS}
    result = {"scope": "tokenizer-only preflight on the frozen synthetic development panel",
              "request_count": len(rows), "panel_manifest_sha256": file_hash(PANEL / "manifest.json"),
              "device": "cpu", "host_architecture": platform.machine(),
              "libraries": {name: version(name) for name in ("transformers", "tokenizers", "jinja2")},
              "input_limit": CAP, "historical_revisions": REVISIONS, "tokenizer_assets_sha256": inputs,
              "additional_system_prompt": None, "tools": False, "arms": arms,
              "gemma_status": "pending_license_and_tokenizer_preflight", "execution_ready": False,
              "cpu_wall_seconds": perf_counter() - started}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
