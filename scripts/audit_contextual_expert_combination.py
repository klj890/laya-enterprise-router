"""Measure whether frozen lexical and semantic experts can complement each other."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from confirm_semantic_context_pairs import CASES, inspect_pairs
from context_pair_training import training_rows
from enterprise_router.candidate_data import normalized_state
from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from enterprise_router.runtime import LABELS
from validate_cached_semantic_encoder import encoded, interaction_features, load_cached_model, task_and_evidence
from validate_context_pair_training import FRESH_CASES, PAIR_WEIGHT, match_arms
from validate_contextual_linear import FEATURES, repeated_in_history, vectors
from validate_contextual_readout import paired_rows
from validate_frozen_encoder import fit_readout
from validate_lexical_routing import development_sets, score_predictions
from validate_text_baselines import fit_naive_bayes


GATE_PASSES = 100
GATE_THRESHOLD = 0.5


def gate_training(frozen, pairs):
    repeats = defaultdict(list)
    for row in frozen:
        if "projection_components" in row:
            task, _ = task_and_evidence(row)
            task_state = [*row["state"][:-1], {"role": "user", "content": task}]
            repeats[normalized_state(task_state)].append(row)
    negatives = []
    for group in repeats.values():
        contexts = {task_and_evidence(row)[1] for row in group}
        if len(contexts) > 1 and len({row["label"] for row in group}) == 1:
            negatives.append(group[0])
    anchors = {}
    positives = {}
    for row in pairs:
        destination = positives if row["projected_subtask_id"] == "subtask-1" else anchors
        destination.setdefault(row["scenario_family_id"], row)
    if set(anchors) != set(positives):
        raise ValueError("Missing gate-training anchor or focus task")
    return ([*positives.values(), *anchors.values(), *negatives],
            [1] * len(positives) + [0] * (len(anchors) + len(negatives)))


def task_vectors(rows):
    return vectors([{"state": [{"role": "user", "content": task_and_evidence(row)[0]}]} for row in rows], "flat")


def fit_gate(rows, labels):
    feature = task_vectors(rows)
    idf = torch.log((1 + len(rows)) / (1 + (feature > 0).sum(dim=0))) + 1
    inputs = F.normalize(feature * idf, dim=1)
    counts = Counter(labels)
    weights = torch.tensor([.5 / counts[label] for label in labels])
    truth = torch.tensor(labels, dtype=torch.float32)
    gate = torch.nn.Linear(FEATURES, 1)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=.03, weight_decay=.01)
    for _ in range(GATE_PASSES):
        optimizer.zero_grad(set_to_none=True)
        loss = weights @ F.binary_cross_entropy_with_logits(gate(inputs).flatten(), truth, reduction="none")
        loss.backward()
        optimizer.step()

    def predict(queries):
        with torch.inference_mode():
            scores = gate(F.normalize(task_vectors(queries) * idf, dim=1)).flatten().sigmoid()
        return ["projection_components" in row and float(value) >= GATE_THRESHOLD and bool(task_and_evidence(row)[1])
                for row, value in zip(queries, scores, strict=True)]

    return predict


def compare(rows, lexical, semantic, selected, *, groups, pairs):
    gold = [row["label"] for row in rows]
    combined = [new if use else old for old, new, use in zip(lexical, semantic, selected, strict=True)]
    oracle = [new if new == label else old for old, new, label in zip(lexical, semantic, gold, strict=True)]
    results = {}
    for name, predictions in (("lexical", lexical), ("semantic", semantic), ("gated", combined), ("oracle", oracle)):
        outcome = score_predictions(rows, predictions, group_by_request=groups)
        del outcome["predictions"]
        if pairs:
            outcome["focus_pairs"] = inspect_pairs(rows, predictions)
        results[name] = outcome
    request_keys = {row["request_id"] for row in rows}
    activated = {row["request_id"] for row, use in zip(rows, selected, strict=True) if use}
    limit = POLICY_THRESHOLDS["fallback_rate"]["maximum"]
    return {"metrics": results, "gate": {
        "rows": len(rows), "selected_rows": sum(selected), "requests": len(request_keys),
        "selected_requests": len(activated), "requests_in_formal_fallback_budget": math.floor(limit * len(request_keys)),
        "actions_changed": sum(old != new for old, new in zip(lexical, combined, strict=True)),
        "lexical_errors_corrected": sum(old != label == new for old, new, label in zip(lexical, combined, gold, strict=True)),
        "lexical_correct_corrupted": sum(old == label != new for old, new, label in zip(lexical, combined, gold, strict=True)),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output path")
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, evaluation, metadata = development_sets(tokenizer, augment=False, include_components=True)
    lexical_corpora, _, lexical_metadata = development_sets(tokenizer, augment=True)
    frozen = corpora["mixed"]
    lexical_rows = lexical_corpora["mixed_augmented"]
    evaluation["original_pairs"] = paired_rows(tokenizer)
    evaluation["recent_pairs"] = paired_rows(tokenizer, cases=FRESH_CASES)
    evaluation["confirmation_pairs"] = paired_rows(tokenizer, cases=CASES)
    evaluation["confirmation_history_pairs"] = repeated_in_history(evaluation["confirmation_pairs"])
    additions = training_rows(tokenizer, explicit=False)
    contrasts = match_arms(additions, training_rows(tokenizer, explicit=True), frozen, evaluation)
    training = [*frozen, *additions]

    gate_rows, gate_labels = gate_training(frozen, additions)
    predict_gate = fit_gate(gate_rows, gate_labels)
    lexical_predict = fit_naive_bayes(lexical_rows)
    model, semantic_tokenizer, sha256, limit = load_cached_model(args.model, args.device)
    cache = {}

    def semantic_features(rows):
        return interaction_features([task_and_evidence(row) for row in rows],
                                    lambda keys: encoded(model, semantic_tokenizer, keys, cache, args.device, limit))

    semantic_predict = fit_readout(semantic_features(training), training, pairs=contrasts, pair_weight=PAIR_WEIGHT)
    results = {}
    for name, rows in evaluation.items():
        lexical = [lexical_predict(row["state"]) for row in rows]
        semantic = [LABELS[index] for index in semantic_predict(semantic_features(rows)).argmax(axis=1)]
        gate = predict_gate(rows)
        results[name] = compare(rows, lexical, semantic, gate, groups=name != "short", pairs=name.endswith("pairs"))
    report = {"scope": "synthetic development only; semantic expert evaluated offline on all rows; oracle uses gold labels",
              "semantic_model_sha256": sha256, "semantic_device": str(next(model.parameters()).device),
              "semantic_precision": "fp32", "semantic_readout_device": "cpu", "semantic_readout_precision": "fp64",
              "semantic_train_sha256": hashlib.sha256(json.dumps(training, ensure_ascii=False,
                                                                 sort_keys=True).encode()).hexdigest(),
              "lexical_train_rows": len(lexical_rows), "lexical_augmentation": lexical_metadata["augmentation"],
              "gate_train_sample_counts": Counter(gate_labels), "gate_threshold": GATE_THRESHOLD,
              "gate_train_origin": "contrastive focus positive; anchors and identical task states with invariant train labels negative",
              **metadata, "results": results}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
