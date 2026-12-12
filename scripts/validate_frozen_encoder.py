"""Evaluate a request-weighted linear readout of frozen Laya embeddings."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from enterprise_router.runtime import LABELS, load_agent
from validate_lexical_routing import development_sets, score_predictions


RIDGE_PENALTY = 0.001
BATCH_SIZE = 16


def embed(agent, rows):
    from laya.common import serialize_state

    features = []
    agent.model.encoder.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH_SIZE):
            states = [serialize_state(row["state"]) for row in rows[start:start + BATCH_SIZE]]
            batch = agent.tok(states, padding=True, add_special_tokens=True, return_tensors="pt").to(agent.device)
            if batch["input_ids"].shape[1] > agent.cfg["max_len"]:
                raise ValueError("Frozen embedding exceeds the verified context budget")
            attended = batch["attention_mask"].unsqueeze(-1)
            hidden = agent.model.encoder(input_ids=batch["input_ids"],
                                         attention_mask=batch["attention_mask"]).last_hidden_state
            pooled = (hidden * attended).sum(dim=1) / attended.sum(dim=1)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
            if not torch.isfinite(pooled).all():
                raise FloatingPointError("Frozen encoder produced a non-finite embedding")
            features.append(pooled.cpu().numpy())
    return np.concatenate(features, axis=0)


def fit_readout(features, rows, *, pairs=(), pair_weight=0.0, stable_pairs=(), stable_weight=0.0, labels=LABELS):
    # Give each complete request the same total weight, regardless of task count.
    counts = Counter(row["request_id"] for row in rows)
    weights = np.array([1.0 / (counts[row["request_id"]] * len(counts)) for row in rows])
    targets = np.eye(len(labels))[[labels.index(row["label"]) for row in rows]]
    feature_mean = weights @ features
    target_mean = weights @ targets
    centered = features - feature_mean
    weighted_transpose = centered.T * weights
    covariance = weighted_transpose @ centered
    response = weighted_transpose @ (targets - target_mean)
    for pair_indices, weight in ((pairs, pair_weight), (stable_pairs, stable_weight)):
        if not pair_indices:
            continue
        first, second = np.asarray(pair_indices).T
        feature_delta = centered[second] - centered[first]
        target_delta = targets[second] - targets[first]
        weighted_delta = feature_delta.T * (weight / len(pair_indices))
        covariance += weighted_delta @ feature_delta
        response += weighted_delta @ target_delta
    covariance.flat[::covariance.shape[0] + 1] += RIDGE_PENALTY
    coefficients = np.linalg.solve(covariance, response)
    return lambda values: (values - feature_mean) @ coefficients + target_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    agent = load_agent(args.model, args.device)
    corpora, evaluation, metadata = development_sets(agent.tok, augment=True)
    rows = corpora["mixed_augmented"]
    before = time.perf_counter()
    train = embed(agent, rows)
    vectors = {name: embed(agent, partition) for name, partition in evaluation.items()}
    embed_seconds = time.perf_counter() - before
    with (args.model / "model.safetensors").open("rb") as model:
        model_hash = hashlib.file_digest(model, "sha256").hexdigest()
    report = {"scope": "train-only readout, fixed development validation and six-case authored diagnostic",
              "checkpoint_sha256": model_hash, "device": str(agent.device), "encoder_precision": "fp32",
              "readout_device": "cpu", "readout_precision": "fp64", "pooling": "attention-masked mean, L2-normalized",
              "request_weighted_ridge_penalty": RIDGE_PENALTY, "embedding_batch_size": BATCH_SIZE,
              "embedding_total_seconds": embed_seconds, "embedding_dim": train.shape[1],
              **metadata, "results": {}}
    train_sizes = {"mixed": len(rows) - metadata["augmentation"]["rows"], "mixed_augmented": len(rows)}
    for name, count in train_sizes.items():
        predict = fit_readout(train[:count], rows[:count])
        choices = {split: [LABELS[index] for index in predict(values).argmax(axis=1)]
                   for split, values in vectors.items()}
        report["results"][name] = {
            "train_rows": count,
            **{split: score_predictions(partition, choices[split], group_by_request=split != "short")
               for split, partition in evaluation.items()},
        }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
