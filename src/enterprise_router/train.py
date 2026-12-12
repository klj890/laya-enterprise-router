"""Supervised head tuning with a frozen encoder/action head and held-out calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

from .runtime import (INPUT_KEYS, LABELS, check_partition_isolation, choose_skip_policy,
                      collate, encode_rows, fit_temperature, load_agent, load_questions,
                      memory_stats, probabilities, raw_logits, read_rows, save_checkpoint,
                      seed_all, synchronize)


def freeze_model(model, unfreeze_last_encoder_layers=0):
    if unfreeze_last_encoder_layers not in (0, 1):
        raise ValueError("Only zero or one final encoder layer is supported")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not (name.startswith("encoder.") or name.startswith("act_head.")))
    if unfreeze_last_encoder_layers:
        layers = getattr(model.encoder, "layers", None)
        if layers is None or len(layers) < unfreeze_last_encoder_layers:
            raise ValueError("Encoder does not expose the requested final layer")
        for layer in layers[-unfreeze_last_encoder_layers:]:
            for parameter in layer.parameters():
                parameter.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def set_training_modes(model, unfreeze_last_encoder_layers=0):
    """Train decision layers and only the explicitly selected encoder tail."""
    model.train()
    model.encoder.eval()
    model.act_head.eval()
    if unfreeze_last_encoder_layers:
        for layer in model.encoder.layers[-unfreeze_last_encoder_layers:]:
            layer.train()


def trainable_state_dict(model):
    """Snapshot every optimized tensor, including an optional encoder tail."""
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if key in trainable}


def accumulation_windows(indices, batch_size, accumulation):
    """Yield optimizer windows; denominator is actual examples even for a partial tail."""
    batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
    for i in range(0, len(batches), accumulation):
        window = batches[i:i + accumulation]
        yield window, sum(map(len, window))


def group_training_requests(rows):
    """Keep every projected subtask in its original request."""
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["request_id"], []).append(index)
    return list(groups.values())


def request_accumulation_windows(groups, batch_size, requests_per_step):
    """Yield row minibatches weighted equally over complete requests."""
    for start in range(0, len(groups), requests_per_step):
        requests = groups[start:start + requests_per_step]
        weighted = [(index, 1 / len(request)) for request in requests for index in request]
        minibatches = [weighted[i:i + batch_size] for i in range(0, len(weighted), batch_size)]
        yield minibatches, len(requests)


def balanced_class_weights(counts):
    """Inverse train frequency; never derive loss weights from held-out labels."""
    if any(counts[label] <= 0 for label in LABELS):
        raise ValueError("--balanced-loss requires every class in the training split")
    total = sum(counts[label] for label in LABELS)
    return [total / (len(LABELS) * counts[label]) for label in LABELS]


def candidate_partitions(data_dir):
    """Read candidate training inputs only, preserving v3 conversation/family isolation."""
    partitions = {split: read_rows(Path(data_dir) / f"{split}.jsonl", split)
                  for split in ("train", "validation")}
    check_partition_isolation(partitions)
    for key in ("scenario_family_id", "conversation_id", "request_id"):
        owners = {}
        for split, rows in partitions.items():
            for row in rows:
                value = row.get(key)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"Candidate v3 rows require {key} in {split}")
                if value in owners and owners[value] != split:
                    raise ValueError(f"Leaked {key} {value!r}: {owners[value]}/{split}")
                owners[value] = split
    return partitions


def request_weighted_nll(logits, rows):
    """Temperature-one NLL: average rows within requests, then requests equally."""
    import torch
    import torch.nn.functional as F
    losses = F.cross_entropy(logits, torch.tensor([LABELS.index(row["label"]) for row in rows],
                                                  device=logits.device), reduction="none")
    requests = {}
    for row, loss in zip(rows, losses):
        requests.setdefault(row["request_id"], []).append(loss)
    return float(torch.stack([torch.stack(values).mean() for values in requests.values()]).mean())


def checkpoint_provenance(source):
    source = Path(source).resolve()
    hashes = {}
    for name in ("model.safetensors", "rl_agent_config.json"):
        digest = hashlib.sha256()
        with (source / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    return {"path": str(source), "sha256": hashes}


def recalibrate_checkpoint(args):
    """Refresh deployment rounding policy using calibration only; preserve all weights."""
    checkpoint = Path(args.base_model).resolve()
    if Path(args.output).resolve() != checkpoint:
        raise ValueError("--calibrate-only requires --output equal to --base-model")
    questions = load_questions(checkpoint / "schema.json")
    rows = read_rows(Path(args.data_dir) / "calibration.jsonl", "calibration")
    agent = load_agent(checkpoint, args.device)
    items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
    logits, _ = raw_logits(agent, items, args.batch_size)
    labels = [item["label"] for item in items]
    temperature, report = fit_temperature(logits, labels)
    policy = choose_skip_policy(probabilities(logits, temperature), labels)
    cfg = dict(agent.cfg)
    cfg["temperature"] = [temperature] * 3
    cfg.pop("temperature_by_options", None)
    (checkpoint / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    (checkpoint / "policy.json").write_text(json.dumps(policy, indent=2, ensure_ascii=False) + "\n")
    metadata_path = checkpoint / "training_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update({"temperature": temperature, "calibration": report, "policy_rounding": "Agent_4_decimals"})
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"recalibrated": str(checkpoint), "temperature": temperature, "policy": policy}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--schema", default="schema.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--head-max-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.00005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--balanced-loss", action="store_true", help="Use inverse training-label frequency weights")
    parser.add_argument("--calibrate-only", action="store_true", help="Refresh existing checkpoint from calibration split only")
    parser.add_argument("--candidate-only", action="store_true",
                        help="E1 v3 candidate: train/validation only; no calibration or deployment policy selection")
    parser.add_argument("--unfreeze-last-encoder-layers", type=int, choices=(0, 1), default=0,
                        help="E3 candidate: additionally train exactly the final encoder layer")
    parser.add_argument("--max-steps", type=int, default=0, help="0=unlimited; smoke-check limit")
    parser.add_argument("--requests-per-step", type=int,
                        help="Average over this many complete requests per optimizer step")
    args = parser.parse_args(argv)
    if args.candidate_only and args.calibrate_only:
        parser.error("--candidate-only and --calibrate-only are mutually exclusive")
    if args.unfreeze_last_encoder_layers and not args.candidate_only:
        parser.error("encoder unfreezing requires --candidate-only")
    if args.requests_per_step is not None and (args.requests_per_step < 1 or not args.candidate_only):
        parser.error("positive --requests-per-step requires --candidate-only")
    if min(args.epochs, args.batch_size, args.accumulation, args.patience) < 1:
        parser.error("epochs/batch-size/accumulation/patience must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.clip_grad) or args.clip_grad <= 0:
        parser.error("lr/clip-grad must be finite and positive")
    if args.max_steps < 0 or args.max_len <= args.head_max_len or args.head_max_len < 1:
        parser.error("max-steps>=0 and max-len>head-max-len>0 required")
    if args.calibrate_only:
        return recalibrate_checkpoint(args)
    began_run = time.perf_counter()
    import torch
    import torch.nn.functional as F
    seed_all(args.seed)
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    if output == Path(args.base_model).resolve() or Path(args.base_model).resolve() in output.parents:
        raise ValueError("Output must not be inside the source checkpoint")
    questions = load_questions(args.schema)
    # Deliberately do not open test.jsonl here.
    partitions = (candidate_partitions(args.data_dir) if args.candidate_only else
                  {split: read_rows(Path(args.data_dir) / f"{split}.jsonl", split)
                   for split in ("train", "validation", "calibration")})
    check_partition_isolation(partitions)
    provenance = checkpoint_provenance(args.base_model) if args.candidate_only else None
    split_sizes = {split: len(rows) for split, rows in partitions.items()}
    class_counts = {split: {label: sum(row["label"] == label for row in rows) for label in LABELS}
                    for split, rows in partitions.items()}
    weight_values = balanced_class_weights(class_counts["train"]) if args.balanced_loss else None
    agent = load_agent(args.base_model, args.device)
    agent.cfg["max_len"], agent.cfg["head_max_len"] = args.max_len, args.head_max_len
    encoded = {split: encode_rows(agent, questions, rows, args.max_len, args.head_max_len)
               for split, rows in partitions.items()}
    if args.requests_per_step:
        for split, rows in partitions.items():
            for row, item in zip(rows, encoded[split], strict=True):
                if row.get("projected_subtask_id") and item["state_truncated"]:
                    raise ValueError(f"Projected subtask would lose input context: {row['id']}")
    loss_weights = torch.tensor(weight_values, dtype=torch.float32, device=agent.device) if weight_values else None
    parameters = freeze_model(agent.model, args.unfreeze_last_encoder_layers)
    trainable = sum(parameter.numel() for parameter in parameters)
    trainable_names = [name for name, parameter in agent.model.named_parameters()
                       if parameter.requires_grad]
    unfrozen_encoder_names = [name for name in trainable_names if name.startswith("encoder.")]
    print(json.dumps({"method": "supervised_cross_entropy_not_RLCD", "trainable_parameters": trainable,
                      "frozen": ["encoder_except_selected_tail", "act_head"],
                      "unfreeze_last_encoder_layers": args.unfreeze_last_encoder_layers,
                      "unfrozen_encoder_tensors": len(unfrozen_encoder_names),
                      "device": str(agent.device),
                      "train_size": split_sizes["train"], "split_sizes": split_sizes,
                      "class_counts": class_counts, "class_weights": weight_values,
                      "seed": args.seed, "max_len": args.max_len, "head_max_len": args.head_max_len,
                      "tokenization_stats": {split: {"rows": len(items),
                         "truncated_rows": sum(item["state_truncated"] for item in items),
                         "state_tokens": sum(item["state_tokens"] for item in items),
                         "state_tokens_kept": sum(item["state_tokens_kept"] for item in items),
                         "max_sequence_tokens": max(len(item["ids"]) for item in items)}
                         for split, items in encoded.items()}}, ensure_ascii=False), flush=True)
    output.mkdir(parents=True)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    best, stale, best_state, steps, history = float("inf"), 0, None, 0, []
    best_epoch = None
    log_path = output / "training_log.jsonl"
    request_groups = group_training_requests(partitions["train"]) if args.requests_per_step else None
    for epoch in range(1, args.epochs + 1):
        set_training_modes(agent.model, args.unfreeze_last_encoder_layers)
        if request_groups is None:
            indices = list(range(len(encoded["train"])))
            random.shuffle(indices)
            windows = accumulation_windows(indices, args.batch_size, args.accumulation)
        else:
            groups = list(request_groups)
            random.shuffle(groups)
            windows = request_accumulation_windows(groups, args.batch_size, args.requests_per_step)
        for window, count in windows:
            synchronize(agent.device)
            began = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for minibatch in window:
                batch_indices, row_weights = (zip(*minibatch) if request_groups is not None else (minibatch, None))
                batch = collate([encoded["train"][index] for index in batch_indices],
                                agent.tok.pad_token_id, agent.device)
                logits, _ = agent.model(*(batch[key] for key in INPUT_KEYS),
                                        detach_encoder=not args.unfreeze_last_encoder_layers)
                loss = F.cross_entropy(logits[:, :3], batch["label"], weight=loss_weights,
                                       reduction="sum" if row_weights is None else "none")
                if row_weights is not None:
                    loss = (loss * torch.tensor(row_weights, device=agent.device, dtype=loss.dtype)).sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                (loss / count).backward()
                loss_sum += float(loss.detach().cpu())
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.clip_grad, error_if_nonfinite=True)
            optimizer.step()
            synchronize(agent.device)
            steps += 1
            entry = {"epoch": epoch, "optimizer_step": steps, "examples": sum(map(len, window)),
                     "loss": loss_sum / count, "grad_norm": float(norm.detach().cpu()),
                     "step_seconds": time.perf_counter() - began, **memory_stats(agent.device)}
            if request_groups is not None:
                entry["requests"] = count
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")
            print(json.dumps(entry), flush=True)
            if args.max_steps and steps >= args.max_steps:
                break
        logits, _ = raw_logits(agent, encoded["validation"], args.batch_size)
        labels = torch.tensor([item["label"] for item in encoded["validation"]])
        val_loss = (request_weighted_nll(logits, partitions["validation"]) if args.candidate_only else
                    float(F.cross_entropy(logits, labels)))
        if not math.isfinite(val_loss):
            raise FloatingPointError("Non-finite validation NLL")
        entry = {"epoch": epoch, "validation_nll": val_loss,
                 "validation_accuracy": float((logits.argmax(-1) == labels).float().mean())}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if val_loss < best:
            best, stale = val_loss, 0
            best_epoch = epoch
            best_state = trainable_state_dict(agent.model)
        else:
            stale += 1
        if stale >= args.patience or (args.max_steps and steps >= args.max_steps):
            break
    agent.model.load_state_dict(best_state, strict=False)
    if args.candidate_only:
        temperature, calibration = 1.0, None
        policy = {"status": "uncalibrated", "enabled": False, "threshold": None,
                  "deployment_ready": False, "calibration_used": False}
    else:
        calibration_logits, _ = raw_logits(agent, encoded["calibration"], args.batch_size)
        calibration_labels = [item["label"] for item in encoded["calibration"]]
        temperature, calibration = fit_temperature(calibration_logits, calibration_labels)
        policy = choose_skip_policy(probabilities(calibration_logits, temperature), calibration_labels)
    metadata = {"method": "supervised_cross_entropy_not_RLCD", "arguments": vars(args),
                "trainable_parameters": trainable, "optimizer_steps": steps,
                "best_validation_nll": best, "best_epoch": best_epoch, "validation_history": history,
                "train_size": split_sizes["train"], "split_sizes": split_sizes,
                "class_counts": class_counts, "class_weights": weight_values,
                "calibration": calibration, "temperature": temperature,
                "test_used": False, "labels": list(LABELS), "inference_precision": "fp32",
                "policy_rounding": "Agent_4_decimals"}
    if args.candidate_only:
        experiment = "E3" if args.unfreeze_last_encoder_layers else "E1"
        metadata.update({"training_mode": "candidate_only", "experiment": experiment,
                         "dataset_version": 3,
                         "deployment_ready": False, "calibration_used": False,
                         "selection_metric": "request_weighted_validation_nll", "selection_temperature": 1.0,
                         "source_checkpoint": provenance, "challenge_used": False,
                         "unfreeze_last_encoder_layers": args.unfreeze_last_encoder_layers,
                         "unfrozen_encoder_parameter_names": unfrozen_encoder_names})
    save_checkpoint(agent, args.base_model, output, questions, temperature, policy, metadata)
    metadata["run_wall_seconds"] = time.perf_counter() - began_run
    metadata["wall_seconds"] = metadata["run_wall_seconds"]
    (output / "training_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"saved": str(output), "temperature": temperature, "skip_policy": policy}), flush=True)


if __name__ == "__main__":
    main()
