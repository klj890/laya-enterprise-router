"""Compare change supervision and invariance supervision on fixed synthetic development triplets."""

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from context_pair_training import training_rows
from context_relation_training import training_requests
from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import LABELS
from independent_long_development import audit_requests, build_requests, project_all
from validate_cached_semantic_encoder import encoded, interaction_features, load_cached_model, task_and_evidence
from validate_context_pair_training import PAIR_WEIGHT, match_arms
from validate_frozen_encoder import RIDGE_PENALTY, fit_readout
from validate_independent_long_development import collect
from validate_lexical_routing import development_sets
from validate_text_baselines import fit_naive_bayes


def relation_pairs(rows, offset):
    by_task = defaultdict(list)
    for index, row in enumerate(rows, offset):
        by_task[(row["scenario_family_id"], row["projected_subtask_id"])].append((index, row))
    switches, stable = [], []
    for members in by_task.values():
        if len(members) != 3 or len({row["is_focus"] for _, row in members}) != 1:
            raise ValueError("Expected three versions of the same task")
        focus = members[0][1]["is_focus"]
        labels = {row["label"] for _, row in members}
        if len(labels) != (3 if focus else 1):
            raise ValueError("Train relationship does not match reference actions")
        pairs = switches if focus else stable
        pairs.extend(combinations((index for index, _ in members), 2))
    return switches, stable


def audit_disjoint(train_requests, development_requests, training, development):
    for key in ("scenario_family_id", "visible_alias", "request_id"):
        if {row[key] for row in train_requests} & {row[key] for row in development_requests}:
            raise ValueError(f"Train and development overlap on {key}")
    def single_tasks(rows):
        return {normalized_state([{"role": "user", "content": task_and_evidence(row)[0]}]) for row in rows}

    if single_tasks(training) & single_tasks(development):
        raise ValueError("A train and development task share normalized wording")
    if {normalized_state(row["state"]) for row in training} & {normalized_state(row["state"]) for row in development}:
        raise ValueError("Train and development contain duplicate input states")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    segmentation_tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    original, evaluation, metadata = development_sets(segmentation_tokenizer, augment=False, include_components=True)
    original_lexical, _, _ = development_sets(segmentation_tokenizer, augment=True)
    added_requests, dev_requests = training_requests(), build_requests()
    train_panel, dev_panel = audit_requests(added_requests), audit_requests(dev_requests)
    added = project_all(added_requests, segmentation_tokenizer)
    development = project_all(dev_requests, segmentation_tokenizer)
    base = original["mixed"]
    old_additions = training_rows(segmentation_tokenizer, explicit=False)
    old_pairs = match_arms(old_additions, training_rows(segmentation_tokenizer, explicit=True), base,
                           {**evaluation, "independent_long_development": development})
    initial = [*base, *old_additions]
    full_train = [*initial, *added]
    audit_disjoint(added_requests, dev_requests, [*full_train, *original_lexical["mixed_augmented"]], development)
    new_switches, new_stable = relation_pairs(added, len(initial))

    model, tokenizer, model_sha, limit = load_cached_model(args.model, args.device)
    cache = {}

    def features(rows):
        return interaction_features([task_and_evidence(row) for row in rows],
                                    lambda keys: encoded(model, tokenizer, keys, cache, args.device, limit))

    train_vectors, eval_vectors = features(full_train), features(development)
    arms = {
        "previous_semantic": (len(initial), old_pairs, ()),
        "extra_data": (len(full_train), old_pairs, ()),
        "switch_supervision": (len(full_train), [*old_pairs, *new_switches], ()),
        "stable_supervision": (len(full_train), old_pairs, new_stable),
        "switch_and_stable_supervision": (len(full_train), [*old_pairs, *new_switches], new_stable),
    }
    results = {}
    for name, (size, switches, stable) in arms.items():
        predict = fit_readout(train_vectors[:size], full_train[:size], pairs=switches, pair_weight=PAIR_WEIGHT,
                              stable_pairs=stable, stable_weight=PAIR_WEIGHT)
        answers = [LABELS[index] for index in predict(eval_vectors).argmax(axis=1)]
        results[name] = collect(development, answers)
    lexical_rows = original_lexical["mixed_augmented"]
    for name, data in (("previous_lexical", lexical_rows), ("extra_data_lexical", [*lexical_rows, *added])):
        model_lexical = fit_naive_bayes(data)
        results[name] = collect(development, [model_lexical(row["state"]) for row in development])
    report = {"scope": "synthetic train intervention on previously measured development; no calibration or blind data",
              "training_panel": train_panel, "development_panel": dev_panel, "model_sha256": model_sha,
              "device": str(next(model.parameters()).device), "encoder_precision": "fp32", "fitting_device": "cpu",
              "fitting_precision": "fp64", "previous_train_rows": len(initial), "expanded_train_rows": len(full_train),
              "old_pair_count": len(old_pairs), "new_switch_pairs": len(new_switches), "new_stable_pairs": len(new_stable),
              "ridge_penalty": RIDGE_PENALTY, "switch_weight": PAIR_WEIGHT, "stable_weight": PAIR_WEIGHT,
              "arms": {name: {"rows": size, "switch_pairs": len(switches), "stable_pairs": len(stable)}
                       for name, (size, switches, stable) in arms.items()},
              "previous_train_sha256": hashlib.sha256(json.dumps(initial, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
              **metadata, "results": results}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
