"""E2 factorized candidate training using train/validation only."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from .factorized import (build_from_laya_agent, factorized_probabilities,
                         request_factorized_losses, request_joint_nll,
                         save_factorized_checkpoint)
from .runtime import (INPUT_KEYS, LABELS, collate, encode_rows, load_agent, load_questions,
                      memory_stats, seed_all, synchronize)
from .train import accumulation_windows, candidate_partitions, checkpoint_provenance


def raw_factorized_logits(model, agent, items, batch_size):
    clear_outputs, knowledge_outputs = [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = collate(items[start:start + batch_size], agent.tok.pad_token_id, agent.device)
            clear, knowledge = model(*(batch[key] for key in INPUT_KEYS))
            if not torch.isfinite(clear).all() or not torch.isfinite(knowledge).all():
                raise FloatingPointError("Non-finite factorized logits")
            clear_outputs.append(clear.cpu())
            knowledge_outputs.append(knowledge.cpu())
    return torch.cat(clear_outputs), torch.cat(knowledge_outputs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--schema", default="schema.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--head-max-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=.00005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.accumulation, args.patience) < 1:
        parser.error("epochs/batch-size/accumulation/patience must be positive")
    if args.max_len <= args.head_max_len or args.head_max_len < 1:
        parser.error("max-len>head-max-len>0 required")
    if (not math.isfinite(args.lr) or args.lr <= 0 or
            not math.isfinite(args.clip_grad) or args.clip_grad <= 0):
        parser.error("lr and clip-grad must be positive finite values")
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    began = time.perf_counter()
    seed_all(args.seed)
    partitions = candidate_partitions(args.data_dir)
    if any(len({row["request_id"] for row in rows}) != len(rows) for rows in partitions.values()):
        raise ValueError("E2 base training requires one row per request; long requests need grouped windows")
    questions = load_questions(args.schema)
    agent = load_agent(args.base_model, args.device)
    agent.cfg["max_len"], agent.cfg["head_max_len"] = args.max_len, args.head_max_len
    encoded = {split: encode_rows(agent, questions, rows, args.max_len, args.head_max_len)
               for split, rows in partitions.items()}
    model = build_from_laya_agent(agent, args.seed)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable = sum(parameter.numel() for parameter in parameters)
    readout_trainable = sum(parameter.numel() for name, parameter in model.named_parameters()
                            if name.startswith(("clear_head.", "knowledge_head.")))
    output.mkdir(parents=True)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    best, stale, best_epoch, best_state, steps = float("inf"), 0, None, None, 0
    history = []
    log_path = output / "training_log.jsonl"
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.eval()
        indices = list(range(len(encoded["train"])))
        random.shuffle(indices)
        for window, count in accumulation_windows(indices, args.batch_size, args.accumulation):
            optimizer.zero_grad(set_to_none=True)
            synchronize(agent.device)
            step_began = time.perf_counter()
            loss_sum = 0.0
            for batch_indices in window:
                items = [encoded["train"][index] for index in batch_indices]
                rows = [partitions["train"][index] for index in batch_indices]
                batch = collate(items, agent.tok.pad_token_id, agent.device)
                clear, knowledge = model(*(batch[key] for key in INPUT_KEYS), detach_encoder=True)
                losses = request_factorized_losses(clear, knowledge, rows)
                loss = losses.sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite E2 training loss")
                (loss / count).backward()
                loss_sum += float(loss.detach().cpu())
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True)
            optimizer.step()
            synchronize(agent.device)
            steps += 1
            entry = {"epoch": epoch, "optimizer_step": steps, "requests": count,
                     "loss": loss_sum / count, "grad_norm": float(norm.cpu()),
                     "step_seconds": time.perf_counter() - step_began, **memory_stats(agent.device)}
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")
            print(json.dumps(entry), flush=True)
        clear, knowledge = raw_factorized_logits(model, agent, encoded["validation"], args.batch_size)
        val_nll = float(request_joint_nll(clear, knowledge, partitions["validation"]))
        labels = torch.tensor([LABELS.index(row["label"]) for row in partitions["validation"]])
        predictions = factorized_probabilities(clear, knowledge).argmax(-1)
        entry = {"epoch": epoch, "validation_nll": val_nll,
                 "validation_accuracy": float((predictions == labels).float().mean())}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if val_nll < best:
            best, stale, best_epoch = val_nll, 0, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                          if not key.startswith("encoder.")}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state, strict=False)
    metadata = {
        "experiment": "E2", "training_mode": "factorized_candidate_only",
        "method": "request_equal_clear_plus_masked_knowledge_bce",
        "arguments": vars(args), "source_checkpoint": checkpoint_provenance(args.base_model),
        "trainable_parameters": trainable, "readout_trainable_parameters": readout_trainable,
        "optimizer_steps": steps, "best_epoch": best_epoch,
        "best_validation_nll": best, "validation_history": history,
        "split_sizes": {split: len(rows) for split, rows in partitions.items()},
        "selection_metric": "request_weighted_joint_validation_nll",
        "selection_temperature": 1.0, "labels": list(LABELS),
        "device": str(agent.device), "precision": "fp32",
        "calibration_used": False, "test_used": False, "challenge_used": False,
        "deployment_ready": False,
    }
    save_factorized_checkpoint(model, args.base_model, output, questions, metadata,
                               dict(agent.cfg), args.seed)
    metadata["run_wall_seconds"] = time.perf_counter() - began
    (output / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"saved": str(output), "best_epoch": best_epoch,
                      "best_validation_nll": best, "deployment_ready": False}), flush=True)


if __name__ == "__main__":
    main()
