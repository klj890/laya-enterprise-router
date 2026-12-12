"""Test task-specific evidence filtering on train/development triplet families."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from context_pair_training import training_rows
from context_relation_training import training_requests
from enterprise_router.runtime import LABELS
from independent_long_development import audit_requests, build_requests, project_all
from validate_cached_semantic_encoder import encoded, interaction_features, load_cached_model, task_and_evidence
from validate_context_pair_training import PAIR_WEIGHT, match_arms
from validate_context_relation_training import audit_disjoint, relation_pairs
from validate_frozen_encoder import RIDGE_PENALTY, fit_readout
from validate_independent_long_development import collect
from validate_lexical_routing import development_sets


def fit_relevance_scores(features, is_relevant):
    if not is_relevant.any() or is_relevant.all():
        raise ValueError("Relevance labels need both classes")
    targets = np.where(is_relevant, 1.0, -1.0)
    weights = np.where(is_relevant, .5 / is_relevant.sum(), .5 / (~is_relevant).sum())
    mean = weights @ features
    centered = features - mean
    weighted = centered.T * weights
    gram = weighted @ centered
    gram.flat[::gram.shape[0] + 1] += RIDGE_PENALTY
    coefficients = np.linalg.solve(gram, weighted @ targets)
    return lambda queries: (queries - mean) @ coefficients


def fit_relevance(features, is_relevant):
    score = fit_relevance_scores(features, is_relevant)
    return lambda queries: score(queries) >= 0


def masked(full, empty, keep):
    return np.where(np.asarray(keep)[:, None], full, empty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    segmentation = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, evaluation, metadata = development_sets(segmentation, augment=False, include_components=True)
    base = corpora["mixed"]
    original_pairs = training_rows(segmentation, explicit=False)
    training, validation = training_requests(), build_requests()
    train_summary, dev_summary = audit_requests(training), audit_requests(validation)
    new_rows, dev_rows = project_all(training, segmentation), project_all(validation, segmentation)
    initial = [*base, *original_pairs]
    train_rows = [*initial, *new_rows]
    audit_disjoint(training, validation, train_rows, dev_rows)
    pairs = match_arms(original_pairs, training_rows(segmentation, explicit=True), base,
                       {**evaluation, "independent_long_development": dev_rows})
    extra_switches, _ = relation_pairs(new_rows, len(initial))

    model, tokenizer, sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tokenizer, keys, cache, args.device, limit)

    base_parts, new_parts, dev_parts = ([task_and_evidence(row) for row in part] for part in (initial, new_rows, dev_rows))
    new_full, dev_full = (interaction_features(parts, encode) for parts in (new_parts, dev_parts))
    new_empty, dev_empty = (interaction_features([(task, "") for task, _ in parts], encode)
                            for parts in (new_parts, dev_parts))
    train_focus = np.asarray([row["is_focus"] for row in new_rows], dtype=bool)
    dev_focus = np.asarray([row["is_focus"] for row in dev_rows], dtype=bool)
    learned_masks = {"learned_mask": fit_relevance(new_full, train_focus)(dev_full),
                     "task_only_relevance_mask": fit_relevance(new_empty, train_focus)(dev_empty)}

    base_features = interaction_features(base_parts, encode)
    action_fit = fit_readout(np.concatenate((base_features, masked(new_full, new_empty, train_focus))), train_rows,
                             pairs=[*pairs, *extra_switches], pair_weight=PAIR_WEIGHT)
    arms = {"unfiltered": dev_full, "gold_relevance_mask": masked(dev_full, dev_empty, dev_focus), "no_evidence": dev_empty}
    arms.update({name: masked(dev_full, dev_empty, keep) for name, keep in learned_masks.items()})
    results = {}
    for name, inputs in arms.items():
        predictions = [LABELS[index] for index in action_fit(inputs).argmax(axis=1)]
        results[name] = collect(dev_rows, predictions)
    relevance_counts = {name: {"focus_kept": int((keep & dev_focus).sum()), "focus_total": int(dev_focus.sum()),
                               "anchors_dropped": int((~keep & ~dev_focus).sum()), "anchors_total": int((~dev_focus).sum())}
                        for name, keep in learned_masks.items()}
    report = {"scope": "synthetic evidence relevance diagnostic; the reference mask uses known development relevance",
              "training_panel": train_summary, "development_panel": dev_summary, "semantic_sha256": sha,
              "device": str(next(model.parameters()).device), "precision": "fp32 embeddings and fp64 CPU readouts",
              "readout_train_rows": len(train_rows), "relevance_train_rows": len(new_rows), "relevance_threshold_score": 0.0,
              "train_sha256": hashlib.sha256(json.dumps(train_rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
              "relevance_counts": relevance_counts,
              "relevance_disagreements": int(np.count_nonzero(learned_masks["learned_mask"]
                                                              != learned_masks["task_only_relevance_mask"])),
              **metadata, "results": results}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
