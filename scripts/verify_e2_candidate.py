"""Verify the E2 factorized candidate without reading held-out evaluation splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from enterprise_router.factorized import (
    build_from_laya_agent,
    factorized_probabilities,
    load_factorized_checkpoint,
    request_joint_nll,
    sha256,
)
from enterprise_router.runtime import (
    INPUT_KEYS,
    LABELS,
    collate,
    encode_rows,
    load_agent,
    load_deployment_policy,
    load_questions,
    read_rows,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="checkpoints/run-3")
    parser.add_argument("--candidate", default="checkpoints/e2-v3-seed42")
    parser.add_argument("--data-dir", default="data-v3")
    parser.add_argument("--output", default="reports/e2-v3-seed42-verification.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args(argv)

    source = Path(args.source).resolve()
    candidate = Path(args.candidate).resolve()
    metadata = json.loads((candidate / "training_metadata.json").read_text())
    source_hash_before = sha256(source / "model.safetensors")

    source_agent = load_agent(source, args.device)
    initial = build_from_laya_agent(source_agent, metadata["arguments"]["seed"])
    initial_state = {key: value.detach().cpu().clone()
                     for key, value in initial.state_dict().items()}
    candidate_state = load_file(str(candidate / "factorized_model.safetensors"))
    if set(initial_state) != set(candidate_state):
        raise RuntimeError("Initial/candidate factorized tensor keys differ")

    frozen_keys = [key for key in candidate_state if key.startswith("encoder.")]
    trainable_keys = [key for key in candidate_state if not key.startswith("encoder.")]
    frozen_changed = sum(not torch.equal(initial_state[key], candidate_state[key])
                         for key in frozen_keys)
    trainable_changed = sum(not torch.equal(initial_state[key], candidate_state[key])
                            for key in trainable_keys)
    readout_keys = [key for key in candidate_state
                    if key.startswith(("clear_head.", "knowledge_head."))]
    readout_changed = sum(not torch.equal(initial_state[key], candidate_state[key])
                          for key in readout_keys)
    if frozen_changed:
        raise RuntimeError(f"{frozen_changed} frozen encoder tensors changed")
    if trainable_changed != len(trainable_keys) or readout_changed != len(readout_keys):
        raise RuntimeError("Not every trainable E2 tensor changed from deterministic initialization")

    model, tokenizer, config = load_factorized_checkpoint(candidate, args.device)
    if tokenizer.pad_token_id != source_agent.tok.pad_token_id:
        raise RuntimeError("Reloaded tokenizer pad token differs from source")
    questions = load_questions(candidate / "schema.json")
    rows = read_rows(Path(args.data_dir) / "validation.jsonl", "validation")
    items = encode_rows(source_agent, questions, rows, config["max_len"], config["head_max_len"])

    clear_parts, knowledge_parts = [], []
    repeat_max_abs_diff = 0.0
    encoder_calls = 0

    def count_encoder(*_):
        nonlocal encoder_calls
        encoder_calls += 1

    hook = model.encoder.register_forward_hook(count_encoder)
    with torch.inference_mode():
        for start in range(0, len(items), args.batch_size):
            batch = collate(items[start:start + args.batch_size], tokenizer.pad_token_id,
                            torch.device(args.device))
            inputs = tuple(batch[key] for key in INPUT_KEYS)
            clear, knowledge = model(*inputs)
            again_clear, again_knowledge = model(*inputs)
            if not torch.isfinite(clear).all() or not torch.isfinite(knowledge).all():
                raise FloatingPointError("Reloaded checkpoint produced non-finite logits")
            repeat_max_abs_diff = max(
                repeat_max_abs_diff,
                float((clear - again_clear).abs().max()),
                float((knowledge - again_knowledge).abs().max()),
            )
            clear_parts.append(clear.cpu())
            knowledge_parts.append(knowledge.cpu())
    hook.remove()
    clear = torch.cat(clear_parts)
    knowledge = torch.cat(knowledge_parts)
    recomputed_nll = float(request_joint_nll(clear, knowledge, rows))
    if abs(recomputed_nll - metadata["best_validation_nll"]) > 1e-7:
        raise RuntimeError("Reloaded validation NLL does not match selected best epoch")
    if repeat_max_abs_diff != 0:
        raise RuntimeError("Repeated eval forward was not deterministic")

    labels = torch.tensor([LABELS.index(row["label"]) for row in rows])
    predictions = factorized_probabilities(clear, knowledge).argmax(-1)
    confusion = torch.zeros((len(LABELS), len(LABELS)), dtype=torch.int64)
    for actual, predicted in zip(labels, predictions):
        confusion[actual, predicted] += 1
    recalls = {label: float(confusion[index, index] / confusion[index].sum())
               for index, label in enumerate(LABELS)}
    accuracy = float((predictions == labels).float().mean())

    log_entries = [json.loads(line) for line in
                   (candidate / "training_log.jsonl").read_text().splitlines() if line.strip()]
    if len(log_entries) != metadata["optimizer_steps"]:
        raise RuntimeError("Training log count does not match optimizer step count")
    peak_allocated = max(entry.get("mps_allocated_mb", 0) for entry in log_entries)
    peak_driver = max(entry.get("mps_driver_mb", 0) for entry in log_entries)

    deployment_blocked = False
    try:
        load_deployment_policy(candidate / "policy.json")
    except RuntimeError:
        deployment_blocked = True
    old_agent_rejected = False
    try:
        load_agent(candidate, args.device)
    except FileNotFoundError:
        old_agent_rejected = True
    if not deployment_blocked or not old_agent_rejected:
        raise RuntimeError("Candidate deployment/legacy-format isolation failed")
    if sha256(source / "model.safetensors") != source_hash_before:
        raise RuntimeError("Source checkpoint changed during verification")

    result = {
        "experiment": "E2",
        "candidate": str(candidate),
        "source": str(source),
        "data_scope": "data-v3 validation only; calibration/test/challenge not read",
        "device": args.device,
        "precision": "fp32",
        "validation_rows": len(rows),
        "recomputed_validation_nll": recomputed_nll,
        "metadata_best_validation_nll": metadata["best_validation_nll"],
        "validation_accuracy": accuracy,
        "confusion_actual_rows_predicted_columns": confusion.tolist(),
        "per_class_recall": recalls,
        "frozen_encoder_tensors": len(frozen_keys),
        "frozen_encoder_tensors_changed": frozen_changed,
        "trainable_tensors": len(trainable_keys),
        "trainable_tensors_changed": trainable_changed,
        "readout_tensors": len(readout_keys),
        "readout_tensors_changed": readout_changed,
        "encoder_forward_calls": encoder_calls,
        "expected_encoder_forward_calls": 2 * ((len(rows) + args.batch_size - 1) // args.batch_size),
        "repeat_forward_max_abs_diff": repeat_max_abs_diff,
        "all_logits_finite": True,
        "deployment_blocked": deployment_blocked,
        "legacy_agent_rejected": old_agent_rejected,
        "source_checkpoint_unchanged": True,
        "best_epoch": metadata["best_epoch"],
        "epochs_executed": len(metadata["validation_history"]),
        "optimizer_steps": metadata["optimizer_steps"],
        "run_wall_seconds": metadata["run_wall_seconds"],
        "mps_allocated_peak_mb": peak_allocated,
        "mps_driver_peak_mb": peak_driver,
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
