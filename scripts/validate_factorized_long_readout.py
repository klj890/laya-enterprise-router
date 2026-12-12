"""Fit direct and factorized readouts over a frozen native Laya decision trunk."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from context_pair_training import training_rows
from enterprise_router.factorized import build_from_laya_agent, factorized_probabilities
from enterprise_router.runtime import INPUT_KEYS, LABELS, collate, encode_rows, load_agent, load_questions
from validate_context_pair_training import FRESH_CASES, match_arms, measure
from validate_contextual_readout import paired_rows
from validate_lexical_routing import development_sets, pair


BATCH_SIZE = 16
SEED = 73
PENALTY = 0.001
MAX_ITERATIONS = 80


def long_axis_labels():
    axes = {}
    for split in ("train", "validation"):
        rows, _ = pair(Path("data-v3-long") / f"{split}.jsonl")
        for row in rows:
            if row["split"] != split:
                raise ValueError("Unexpected long-data split")
            for task in row["subtasks"]:
                identity = f"{row['id']}:{task['subtask_id']}"
                if identity in axes:
                    raise ValueError(f"Duplicate axis labels: {identity}")
                axes[identity] = task["task_clear"], task["requires_enterprise_knowledge"]
    return axes


def axis_targets(rows, labels):
    clear, knowledge = [], []
    for row in rows:
        action = row["label"]
        derived = (action != "clarify", None if action == "clarify" else action == "retrieve")
        native = (row["task_clear"], row["requires_enterprise_knowledge"]) if "task_clear" in row else derived
        observed = labels.get(row["id"], native)
        if observed != derived:
            raise ValueError(f"Action and axis annotations disagree: {row['id']}")
        clear.append(derived[0])
        knowledge.append(derived[1] is True)
    return torch.tensor(clear, dtype=torch.bool), torch.tensor(knowledge, dtype=torch.bool)


def marker_features(agent, trunk, questions, rows):
    items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
    if any(item["state_truncated"] for item in items):
        raise ValueError("Truncated input would invalidate the factor analysis")
    captured = []

    def save_features(_, inputs):
        captured.append(inputs[0].detach().cpu())

    hook = trunk.clear_head.register_forward_pre_hook(save_features)
    try:
        with torch.inference_mode():
            for start in range(0, len(items), BATCH_SIZE):
                batch = collate(items[start:start + BATCH_SIZE], agent.tok.pad_token_id, agent.device)
                trunk(*(batch[key] for key in INPUT_KEYS))
    finally:
        hook.remove()
    features = F.normalize(torch.cat(captured).double(), dim=1)
    if len(features) != len(rows) or not torch.isfinite(features).all():
        raise ValueError("Unexpected frozen feature matrix")
    return features


def fit(features, rows, axes, *, factorized):
    targets = torch.tensor([LABELS.index(row["label"]) for row in rows])
    clear, knowledge = axis_targets(rows, axes)
    requests = Counter(row["request_id"] for row in rows)
    known = Counter(row["request_id"] for row, label in zip(rows, clear.tolist(), strict=True) if label)
    weights = torch.tensor([1 / (len(requests) * requests[row["request_id"]]) for row in rows], dtype=torch.float64)
    known_weights = torch.tensor([1 / (len(requests) * known[row["request_id"]]) if label else 0.0
                                  for row, label in zip(rows, clear.tolist(), strict=True)], dtype=torch.float64)
    weights = weights / weights.sum()
    layer = torch.nn.Linear(features.shape[1], 2 if factorized else 3, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=MAX_ITERATIONS, line_search_fn="strong_wolfe")

    def loss_at_current_weights():
        outputs = layer(features)
        if factorized:
            clear_loss = F.binary_cross_entropy_with_logits(outputs[:, 0], clear.double(), reduction="none")
            kind_loss = F.binary_cross_entropy_with_logits(outputs[:, 1], knowledge.double(), reduction="none")
            loss = weights @ clear_loss + known_weights @ kind_loss
        else:
            loss = weights @ F.cross_entropy(outputs, targets, reduction="none")
        return loss + PENALTY * layer.weight.square().sum() / 2

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = loss_at_current_weights()
        loss.backward()
        return loss

    optimizer.step(closure)
    final = loss_at_current_weights().detach().item()
    if not torch.isfinite(layer.weight).all() or not torch.isfinite(layer.bias).all():
        raise FloatingPointError("Non-finite fitted readout")
    return layer.eval(), {"objective": final, "iterations": optimizer.state[layer.weight]["n_iter"]}


def hard_actions(clear, knowledge):
    return ["clarify" if not clear_label else "retrieve" if know_label else "skip"
            for clear_label, know_label in zip(clear.tolist(), knowledge.tolist(), strict=True)]


def factor_breakdown(rows, clear, knowledge, axes):
    gold_clear, gold_knowledge = axis_targets(rows, axes)
    correct_reference = [row["label"] for row in rows]
    if hard_actions(gold_clear, gold_knowledge) != correct_reference:
        raise ValueError("Gold axes do not reconstruct reference actions")
    result = {"clear": {"correct": int((clear == gold_clear).sum()), "total": len(rows)},
              "known_knowledge": {"correct": int((knowledge[gold_clear] == gold_knowledge[gold_clear]).sum()),
                                  "total": int(gold_clear.sum())}}
    for name, decisions in (
        ("cascade", hard_actions(clear, knowledge)),
        ("oracle_clear", hard_actions(gold_clear, knowledge)),
        ("oracle_knowledge", hard_actions(clear, torch.where(gold_clear, gold_knowledge, knowledge))),
    ):
        result[name] = {label: {"correct": sum(p == g for p, g in zip(decisions, correct_reference, strict=True) if g == label),
                                "total": correct_reference.count(label)} for label in LABELS}
    return result


def evaluate(evaluation, features, direct, factorized, axes):
    with torch.inference_mode():
        direct_scores = {split: direct(values) for split, values in features.items()}
        factors = {split: factorized(values).unbind(dim=1) for split, values in features.items()}
        joint = {split: factorized_probabilities(*logits) for split, logits in factors.items()}
    return {
        "direct": measure(evaluation, lambda name, _: [LABELS[i] for i in direct_scores[name].argmax(-1).tolist()]),
        "factorized_joint": measure(evaluation, lambda name, _: [LABELS[i] for i in joint[name].argmax(-1).tolist()]),
        "factorized_cascade": measure(evaluation, lambda name, _: hard_actions(*(value >= 0 for value in factors[name]))),
        "components": {split: factor_breakdown(rows, *(value >= 0 for value in factors[split]), axes)
                       for split, rows in evaluation.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=Path("checkpoints/run-3"), type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    torch.set_num_threads(2)
    agent = load_agent(args.model, args.device)
    questions = load_questions(args.model / "schema.json")
    trunk = build_from_laya_agent(agent, SEED).eval()
    corpora, evaluation, metadata = development_sets(agent.tok, augment=False)
    base = corpora["mixed"]
    evaluation.update(observed_pairs=paired_rows(agent.tok), fresh_pairs=paired_rows(agent.tok, cases=FRESH_CASES))
    added = training_rows(agent.tok, explicit=False)
    explicit = training_rows(agent.tok, explicit=True)
    match_arms(added, explicit, base, evaluation)
    axes = long_axis_labels()
    train = marker_features(agent, trunk, questions, [*base, *added])
    development = {split: marker_features(agent, trunk, questions, rows) for split, rows in evaluation.items()}
    with (args.model / "model.safetensors").open("rb") as weights:
        checkpoint = hashlib.file_digest(weights, "sha256").hexdigest()
    report = {"scope": "frozen native Laya trunk, local train-only readouts, development and oracle error attribution",
              "checkpoint_sha256": checkpoint, "device": str(agent.device), "trunk_precision": "fp32",
              "readout_device": "cpu", "readout_precision": "fp64", "feature_dim": train.shape[1],
              "batch_size": BATCH_SIZE, "regularization": PENALTY, "max_iterations": MAX_ITERATIONS,
              "fixed_cascade_probability_threshold": .5, **metadata, "results": {}}
    for name, rows in (("mixed", base), ("mixed_plus_paired", [*base, *added])):
        direct, direct_fit = fit(train[:len(rows)], rows, axes, factorized=False)
        factorized, factorized_fit = fit(train[:len(rows)], rows, axes, factorized=True)
        report["results"][name] = {"train_rows": len(rows), "direct_fit": direct_fit, "factorized_fit": factorized_fit,
                                   **evaluate(evaluation, development, direct, factorized, axes)}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
