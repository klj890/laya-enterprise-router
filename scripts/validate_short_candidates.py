"""Compare frozen or rebuilt checkpoints on identical short validation inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

from enterprise_router.evaluate import classification_metrics
from enterprise_router.runtime import LABELS, checkpoint_artifact_hashes, encode_rows, load_agent, load_questions, raw_logits, read_rows
from enterprise_router.train import request_weighted_nll


def measure(checkpoint, rows, device):
    artifacts = checkpoint_artifact_hashes(checkpoint)
    start = time.perf_counter()
    agent = load_agent(checkpoint, device)
    load_seconds = time.perf_counter() - start
    questions = load_questions(checkpoint / "schema.json")
    items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
    raw_logits(agent, items[:4], 4)
    logits, timing = raw_logits(agent, items, 4)
    if checkpoint_artifact_hashes(checkpoint) != artifacts:
        raise ValueError("Checkpoint artifacts changed during short validation")
    expected = [row["label"] for row in rows]
    predicted = [LABELS[index] for index in logits.argmax(-1).tolist()]
    metrics = classification_metrics(expected, predicted)
    slices = defaultdict(list)
    for index, row in enumerate(rows):
        slices[f"domain:{row['domain']}"].append(index)
        slices[f"turns:{'single' if len(row['state']) == 1 else 'multi'}"].append(index)
        slices[f"execution:{row['expected_execution']}"].append(index)
    deficit = {}
    for i, cls in enumerate(LABELS):
        floor = .95 if cls == "retrieve" else .90
        class_record = metrics["class_metrics"][cls]
        deficit[cls] = max(0, math.ceil(floor * class_record["support"]) - metrics["confusion_matrix"][i][i])
    result = {
        "model": str(checkpoint), "checkpoint_artifacts_sha256": artifacts,
        "device": str(agent.device), "model_load_seconds": load_seconds,
        "validation_nll_at_temperature_1": request_weighted_nll(logits, rows),
        "forward_total_seconds": sum(timing), "truncated_rows": sum(item["state_truncated"] for item in items),
        "classification": metrics, "minimum_corrected_rows_by_action": deficit,
        "minimum_corrected_rows_if_only_redecision": sum(deficit.values()),
        "ten_percent_fallback_max_rows": len(rows) // 10,
        "slices": {key: classification_metrics([expected[i] for i in indices], [predicted[i] for i in indices])
                   for key, indices in sorted(slices.items())},
        "predictions": [{"id": row["id"], "gold": truth, "raw_action": guess}
                        for row, truth, guess in zip(rows, expected, predicted, strict=True)],
    }
    del agent
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, nargs="+", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data-v3"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    validation = args.data_dir / "validation.jsonl"
    rows = read_rows(validation, "validation")
    result = {"split": "validation", "sha256": hashlib.sha256(validation.read_bytes()).hexdigest(),
              "precision": "fp32", "batch_size": 4, "warmup_batches": 1,
              "results": [measure(path, rows, args.device) for path in args.models]}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
