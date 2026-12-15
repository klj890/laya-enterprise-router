"""Verify E3 encoder-tail tuning without reading calibration/test/challenge."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from enterprise_router.runtime import (LABELS, encode_rows, load_agent,
                                       load_deployment_policy, load_questions,
                                       probabilities, raw_logits, read_rows)
from enterprise_router.train import request_weighted_nll


def validation_data_scope(data_dir):
    return f"{Path(data_dir).as_posix()} validation only; calibration/test/challenge not read"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="checkpoints/e1-v3-seed42")
    parser.add_argument("--candidate", default="checkpoints/e3-v3-seed42")
    parser.add_argument("--data-dir", default="data-v3")
    parser.add_argument("--output", default="reports/e3-v3-seed42-verification.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)
    source, candidate = Path(args.source).resolve(), Path(args.candidate).resolve()
    metadata = json.loads((candidate / "training_metadata.json").read_text())
    target = set(metadata["unfrozen_encoder_parameter_names"])
    if metadata.get("experiment") != "E3" or metadata.get("unfreeze_last_encoder_layers") != 1:
        raise RuntimeError("Candidate does not declare the frozen E3 configuration")

    frozen_total = frozen_changed = target_changed = 0
    decision_total = decision_changed = 0
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as left:
        with safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as right:
            if set(left.keys()) != set(right.keys()):
                raise RuntimeError("Source/candidate tensor keys differ")
            if not target.issubset(left.keys()):
                raise RuntimeError("Declared E3 target tensor is missing")
            for key in left.keys():
                equal = torch.equal(left.get_tensor(key), right.get_tensor(key))
                if key in target:
                    target_changed += not equal
                elif key.startswith(("encoder.", "act_head.")):
                    frozen_total += 1
                    frozen_changed += not equal
                else:
                    decision_total += 1
                    decision_changed += not equal
    if frozen_changed:
        raise RuntimeError(f"{frozen_changed} non-target frozen tensors changed")
    if target_changed != len(target):
        raise RuntimeError("Not every declared E3 encoder-tail tensor changed")
    if not decision_changed:
        raise RuntimeError("No decision-layer tensor changed")

    agent = load_agent(candidate, args.device)
    questions = load_questions(candidate / "schema.json")
    rows = read_rows(Path(args.data_dir) / "validation.jsonl", "validation")
    items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
    logits, times = raw_logits(agent, items, args.batch_size)
    recomputed_nll = request_weighted_nll(logits, rows)
    if abs(recomputed_nll - metadata["best_validation_nll"]) > 1e-7:
        raise RuntimeError("Reloaded validation NLL does not match selected best epoch")
    labels = torch.tensor([LABELS.index(row["label"]) for row in rows])
    predictions = probabilities(logits, 1.0).argmax(-1)
    confusion = torch.zeros((len(LABELS), len(LABELS)), dtype=torch.int64)
    for actual, predicted in zip(labels, predictions):
        confusion[actual, predicted] += 1
    recalls = {label: float(confusion[index, index] / confusion[index].sum())
               for index, label in enumerate(LABELS)}

    log_entries = [json.loads(line) for line in
                   (candidate / "training_log.jsonl").read_text().splitlines() if line.strip()]
    if len(log_entries) != metadata["optimizer_steps"]:
        raise RuntimeError("Training log count does not match optimizer step count")
    deployment_blocked = False
    try:
        load_deployment_policy(candidate / "policy.json")
    except RuntimeError:
        deployment_blocked = True
    if not deployment_blocked:
        raise RuntimeError("E3 candidate policy was not blocked")

    result = {
        "experiment": "E3",
        "candidate": str(candidate),
        "source": str(source),
        "data_scope": validation_data_scope(args.data_dir),
        "device": str(agent.device),
        "precision": "fp32",
        "validation_rows": len(rows),
        "recomputed_validation_nll": recomputed_nll,
        "metadata_best_validation_nll": metadata["best_validation_nll"],
        "validation_accuracy": float((predictions == labels).float().mean()),
        "confusion_actual_rows_predicted_columns": confusion.tolist(),
        "per_class_recall": recalls,
        "target_encoder_tensors": len(target),
        "target_encoder_tensors_changed": target_changed,
        "frozen_tensors": frozen_total,
        "frozen_tensors_changed": frozen_changed,
        "decision_tensors": decision_total,
        "decision_tensors_changed": decision_changed,
        "reload_logits_finite": bool(torch.isfinite(logits).all()),
        "forward_batches": len(times),
        "deployment_blocked": deployment_blocked,
        "best_epoch": metadata["best_epoch"],
        "epochs_executed": len(metadata["validation_history"]),
        "optimizer_steps": metadata["optimizer_steps"],
        "run_wall_seconds": metadata["run_wall_seconds"],
        "mps_allocated_peak_mb": max(entry.get("mps_allocated_mb", 0) for entry in log_entries),
        "mps_driver_peak_mb": max(entry.get("mps_driver_mb", 0) for entry in log_entries),
        "calibration_used": metadata["calibration_used"],
        "test_used": metadata["test_used"],
        "challenge_used": metadata["challenge_used"],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
