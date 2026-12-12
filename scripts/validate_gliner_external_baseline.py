"""Run a pinned zero-shot GLiNER baseline on the same frozen development requests."""

import argparse
from collections import Counter
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from laya.common import serialize_state
import torch
from transformers import AutoTokenizer

from audit_research_comparisons import group_interval, paired
from audit_routing_development_gates import bind, reference_rows
from enterprise_router.protocol import final_action_metrics, nearest_rank_percentile, wilson_interval
from enterprise_router.runtime import LABELS
from project_long_training import project


REVISION = "36e46e4c94b7307e8bd59b23b6dfa36519a23269"
WEIGHTS_SHA = "9efe0f88c99f2aa794452e9559dc60e98d60d9fa2bf1b60cf2710411b6da5b4e"
TOKENIZER_SHA = "c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a"
DESCRIPTIONS = {"retrieve": "任务明确但需要额外企业知识库资料。", "skip": "可直接处理或仅需实时工具。",
                "clarify": "任务或对象不明确，需要用户补充。"}
ARMS = {"label_names": {"rag_action": list(LABELS)},
        "short_descriptions": {"rag_action": {"labels": DESCRIPTIONS}}}
ROOT = Path(__file__).resolve().parents[1]
REBUILD = ROOT / "reports/evidence/e3-mps-rebuild-2026-11-29"


def hashes(directory):
    result = {}
    for name in ("model.safetensors", "tokenizer.json", "config.json", "encoder_config/config.json", "tokenizer_config.json"):
        with (directory / name).open("rb") as stream:
            result[name] = file_digest(stream, "sha256").hexdigest()
    if result["model.safetensors"] != WEIGHTS_SHA or result["tokenizer.json"] != TOKENIZER_SHA:
        raise ValueError("GLiNER weights or tokenizer differ from the pinned model revision")
    return result


def model_inputs(model, rows, schema):
    texts = [serialize_state(row["state"]) for row in rows]
    native_schema = model._classification_schema(schema)
    lengths = []
    for text in texts:
        record = model.processor.transform_record(text, native_schema, max_len=None)
        lengths.append((len(record.input_ids), len(record.start_token_idx)))
    return texts, lengths


def classify(model, rows, schema, max_len):
    texts, lengths = model_inputs(model, rows, schema)
    accepted = [index for index, (tokens, words) in enumerate(lengths) if max(tokens, words) <= max_len]
    choices = ["missing"] * len(texts)
    durations = []
    for start in range(0, len(accepted), 8):
        indexes = accepted[start:start + 8]
        began = perf_counter()
        outputs = model.batch_classify_text([texts[index] for index in indexes], schema,
                                            batch_size=8, threshold=0.0, max_len=max_len)
        durations.append((perf_counter() - began) * 1000)
        for index, output in zip(indexes, outputs, strict=True):
            choice = output.get("rag_action")
            if choice not in LABELS:
                raise ValueError(f"Unexpected GLiNER raw output at row {index}: {choice!r}")
            choices[index] = choice
    return choices, {"count": len(rows), "coverage_blocked": len(rows) - len(accepted),
                     "max_encoded_tokens_including_schema": max(tokens for tokens, _ in lengths),
                     "warm_batch_p95_ms": nearest_rank_percentile(durations, .95) if durations else None,
                     "warm_batches_total_seconds": sum(durations) / 1000}


def score(rows, choices, *, clustered=False):
    labels = [row["label"] for row in rows]
    correct = [label == choice for label, choice in zip(labels, choices, strict=True)]
    accuracy = (group_interval([row["scenario_family_id"] for row in rows], correct) if clustered
                else wilson_interval(sum(correct), len(rows)))
    return {"accuracy": accuracy, "actions": final_action_metrics([{"gold_action": label, "final_action": choice}
                                                                   for label, choice in zip(labels, choices, strict=True)])}


def long_exact(projected, choices, reference):
    per_request = Counter()
    for row, choice in zip(projected, choices, strict=True):
        per_request[row["request_id"]] += row["label"] == choice
    return [per_request[row["request_id"]] == row["gold_subtask_count"] for row in reference]


def compare(model, segmentation, max_len):
    short_archive = json.loads((REBUILD / "short-validation-comparison.json").read_text())
    long_archive = json.loads((REBUILD / "long-validation-comparison.json").read_text())
    short = reference_rows(ROOT / "data-v3/validation.jsonl", short_archive["sha256"])
    long = reference_rows(ROOT / "data-v3-long/validation.jsonl", long_archive["data_sha256"])
    projected = [row for request in long for row in project(request, "validation", segmentation)]
    e3_short = [row["label"] == prediction["raw_action"] for row, prediction in
                bind(short, short_archive["results"][-1]["predictions"], "E3 short")]
    e3_long = [prediction["complete"] for _, prediction in bind(long, long_archive["runs"]["8"]["requests"], "E3 long")]
    results = {}
    for name, schema in ARMS.items():
        short_choices, short_cost = classify(model, short, schema, max_len)
        long_choices, long_cost = classify(model, projected, schema, max_len)
        exact = long_exact(projected, long_choices, long)
        buckets = {"all": exact, **{str(size): [ok for row, ok in zip(long, exact, strict=True)
                                              if row["gold_subtask_count"] == size] for size in (2, 4, 8)}}
        results[name] = {
            "short_actions": score(short, short_choices), "long_subtask_actions": score(projected, long_choices, clustered=True),
            "long_exact": {key: {"correct": sum(hits), "total": len(hits)} for key, hits in buckets.items()},
            "short_paired_e3_to_gliner": paired([row["scenario_family_id"] for row in short], e3_short,
                                                [row["label"] == choice for row, choice in zip(short, short_choices, strict=True)]),
            "long_paired_e3_to_gliner": paired([row["scenario_family_id"] for row in long], e3_long, exact),
            "short_timing": short_cost, "long_timing": long_cost,
        }
        print(f"Completed {name}: {len(short_choices)} short and {len(long_choices)} long subtask decisions", flush=True)
    return results, {"short": short_archive["sha256"], "long": long_archive["data_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    from gliner2 import AutoExtractor

    artifacts = hashes(args.model)
    torch.set_num_threads(4)
    start = perf_counter()
    model = AutoExtractor.from_pretrained(str(args.model.resolve()), map_location=args.device).float().eval()
    if str(next(model.parameters()).device).split(":")[0] != args.device:
        raise RuntimeError("GLiNER did not load on the requested device")
    max_len = min(int(model.encoder.config.max_position_embeddings), int(model.config.max_len))
    cold = perf_counter() - start
    start = perf_counter()
    model.batch_classify_text(["用户询问两项给定金额之和。"], ARMS["short_descriptions"], batch_size=8, max_len=max_len)
    first = perf_counter() - start
    segmentation = AutoTokenizer.from_pretrained(ROOT / "checkpoints/run-3/tokenizer", local_files_only=True)
    results, data_hashes = compare(model, segmentation, max_len)
    if hashes(args.model) != artifacts:
        raise ValueError("Public checkpoint files changed during evaluation")
    evidence = {"scope": "zero-shot actions on frozen synthetic validation; raw historical E3 comparison; no backend execution",
                "model": "fastino/GLiNER2.5-multi-Decide", "revision": REVISION, "model_sha256": artifacts,
                "device": args.device, "precision": "fp32", "batch_size": 8, "inference_max_tokens": max_len,
                "model_load_seconds": cold, "first_inference_seconds": first, "data_hashes": data_hashes,
                "dependencies": {name: version(name) for name in ("gliner2", "transformers", "torch", "requests",
                                                                   "urllib3", "charset-normalizer")},
                "arms": ARMS, "results": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
