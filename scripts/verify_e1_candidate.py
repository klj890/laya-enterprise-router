"""Verify E1 candidate export, frozen tensors, reload, and deployment block."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from enterprise_router.runtime import (encode_rows, load_agent, load_deployment_policy,
                                       load_questions, raw_logits, read_rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="checkpoints/run-3")
    parser.add_argument("--candidate", default="checkpoints/e1-v3-seed42")
    parser.add_argument("--data-dir", default="data-v3")
    parser.add_argument("--output", default="reports/e1-v3-seed42-verification.json")
    parser.add_argument("--device", default="mps")
    args = parser.parse_args(argv)
    source = Path(args.source).resolve()
    candidate = Path(args.candidate).resolve()
    frozen_total = frozen_changed = trainable_total = trainable_changed = 0
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as left:
        with safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as right:
            if set(left.keys()) != set(right.keys()):
                raise RuntimeError("Source/candidate tensor keys differ")
            for key in left.keys():
                equal = torch.equal(left.get_tensor(key), right.get_tensor(key))
                if key.startswith(("encoder.", "act_head.")):
                    frozen_total += 1
                    frozen_changed += not equal
                else:
                    trainable_total += 1
                    trainable_changed += not equal
    if frozen_changed:
        raise RuntimeError(f"{frozen_changed} frozen tensors changed")
    if not trainable_changed:
        raise RuntimeError("No trainable tensor changed")
    metadata = json.loads((candidate / "training_metadata.json").read_text())
    questions = load_questions(candidate / "schema.json")
    rows = read_rows(Path(args.data_dir) / "validation.jsonl", "validation")[:3]
    agent = load_agent(candidate, args.device)
    items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
    logits, _ = raw_logits(agent, items, batch_size=3)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Reloaded checkpoint produced non-finite logits")
    deployment_blocked = False
    try:
        load_deployment_policy(candidate / "policy.json")
    except RuntimeError:
        deployment_blocked = True
    if not deployment_blocked:
        raise RuntimeError("Candidate policy was not blocked from deployment")
    result = {
        "experiment": "E1",
        "candidate": str(candidate),
        "source": str(source),
        "device": str(agent.device),
        "precision": "fp32",
        "frozen_tensors": frozen_total,
        "frozen_tensors_changed": frozen_changed,
        "trainable_tensors": trainable_total,
        "trainable_tensors_changed": trainable_changed,
        "reload_logits_shape": list(logits.shape),
        "reload_logits_finite": True,
        "deployment_blocked": deployment_blocked,
        "best_epoch": metadata["best_epoch"],
        "best_validation_nll": metadata["best_validation_nll"],
        "optimizer_steps": metadata["optimizer_steps"],
        "run_wall_seconds": metadata["run_wall_seconds"],
        "calibration_used": metadata["calibration_used"],
        "test_used": metadata["test_used"],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
