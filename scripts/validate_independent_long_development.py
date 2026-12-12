"""Replay fixed models on synthetic triplets with independently assigned identifiers."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from audit_contextual_expert_combination import fit_gate, gate_training
from audit_long_generator_shortcuts import fit_periodic, fit_transitions, visible_id
from context_pair_training import training_rows
from enterprise_router.candidate_data import normalized_state
from enterprise_router.long_route import classify_states
from enterprise_router.runtime import LABELS, load_agent, load_questions
from independent_long_development import audit_requests, build_requests, project_all
from validate_cached_semantic_encoder import encoded, interaction_features, load_cached_model, task_and_evidence
from validate_context_pair_training import PAIR_WEIGHT, match_arms
from validate_frozen_encoder import fit_readout
from validate_lexical_routing import development_sets, pair, score_predictions
from validate_text_baselines import fit_naive_bayes


def collect(rows, predictions):
    report = score_predictions(rows, predictions, group_by_request=True)
    del report["predictions"]
    focus = defaultdict(list)
    anchors = defaultdict(list)
    for row, action in zip(rows, predictions, strict=True):
        if row["is_focus"]:
            focus[row["scenario_family_id"]].append((row["label"], action))
        else:
            anchors[(row["scenario_family_id"], row["projected_subtask_id"])].append((row["label"], action))
    report["focus"] = {"correct": sum(gold == action for family in focus.values() for gold, action in family),
                       "total": sum(map(len, focus.values())), "triplets": len(focus),
                       "all_three_correct": sum(all(gold == action for gold, action in family) for family in focus.values())}
    report["anchors"] = {"correct": sum(gold == action for family in anchors.values() for gold, action in family),
                         "total": sum(map(len, anchors.values())), "stable_task_triplets": len(anchors),
                         "all_three_correct": sum(all(gold == action for gold, action in family) for family in anchors.values()),
                         "predicted_action_changed": sum(len({action for _, action in family}) > 1 for family in anchors.values())}
    return report


def predict_from_old_ids(requests, rows):
    original, _ = pair(Path("data-v3-long/train.jsonl"))
    period, prefixes = fit_periodic(original)
    transitions = fit_transitions(original)
    outputs = {}
    for request in requests:
        labels = prefixes[visible_id(request) % period].copy()
        while len(labels) < len(request["subtasks"]):
            labels.append(transitions[tuple(labels[-2:])])
        outputs.update({f"{request['id']}:{task['subtask_id']}": label
                        for task, label in zip(request["subtasks"], labels, strict=True)})
    return [outputs[row["id"]] for row in rows]


def native(rows, device):
    path = Path("checkpoints/run-3")
    agent = load_agent(path, device)
    questions = load_questions(path / "schema.json")
    requests = defaultdict(list)
    for row in rows:
        requests[row["request_id"]].append(row)
    outputs = []
    for request_rows in requests.values():
        decisions, timing = classify_states(agent, questions, [row["state"] for row in request_rows], None, 8)
        if len(decisions) != len(request_rows) or timing["truncated_rows"]:
            raise ValueError("Native checkpoint projected a truncated or missing decision")
        outputs.extend(decision["action"] for decision in decisions)
    with (path / "model.safetensors").open("rb") as stream:
        checkpoint = hashlib.file_digest(stream, "sha256").hexdigest()
    return outputs, checkpoint


def semantic_actions(model_path, device, train, contrasts, rows):
    encoder, tokenizer, digest, limit = load_cached_model(model_path, device)
    cache = {}

    def features(partition):
        return interaction_features([task_and_evidence(row) for row in partition],
                                    lambda keys: encoded(encoder, tokenizer, keys, cache, device, limit))

    predict = fit_readout(features(train), train, pairs=contrasts, pair_weight=PAIR_WEIGHT)
    return [LABELS[index] for index in predict(features(rows)).argmax(axis=1)], digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output path")
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    requests = build_requests()
    panel = audit_requests(requests)
    rows = project_all(requests, tokenizer)
    corpora, evaluation, metadata = development_sets(tokenizer, augment=False, include_components=True)
    base = corpora["mixed"]
    lexical_corpora, _, _ = development_sets(tokenizer, augment=True)
    lexical_rows = lexical_corpora["mixed_augmented"]
    additions = training_rows(tokenizer, explicit=False)
    contrasts = match_arms(additions, training_rows(tokenizer, explicit=True), base,
                           {**evaluation, "independent_long_development": rows})
    train = [*base, *additions]
    seen = {normalized_state(row["state"]) for row in [*train, *lexical_rows]}
    if any(normalized_state(row["state"]) in seen for row in rows):
        raise ValueError("New development rows overlap existing training text")

    lexical_model = fit_naive_bayes(lexical_rows)
    lexical = [lexical_model(row["state"]) for row in rows]
    task_only = [lexical_model([{"role": "user", "content": task_and_evidence(row)[0]}]) for row in rows]
    ids_only = predict_from_old_ids(requests, rows)

    gate_rows, gate_labels = gate_training(base, additions)
    selected = fit_gate(gate_rows, gate_labels)(rows)
    semantic, semantic_sha = semantic_actions(args.model, args.device, train, contrasts, rows)
    native_actions, native_sha = native(rows, args.device)
    hybrid = [new if use else old for old, new, use in zip(lexical, semantic, selected, strict=True)]
    oracle = [new if new == row["label"] else old for old, new, row in zip(lexical, semantic, rows, strict=True)]
    results = {name: collect(rows, decisions) for name, decisions in (
        ("old_tenant_period", ids_only), ("task_only_lexical", task_only), ("lexical", lexical),
        ("semantic", semantic), ("prior_gate", hybrid), ("native_run3", native_actions),
        ("gold_oracle_lexical_or_semantic", oracle),
    )}
    for control in ("old_tenant_period", "task_only_lexical"):
        if results[control]["focus"]["correct"] != panel["families"]:
            raise ValueError("A control saw information other than its allowed inputs")
    report = {"scope": "new authored synthetic development; fixed models; no fitting or threshold selection on the panel",
              "panel": panel, "fixed_inputs": metadata["inputs"], "native_sha256": native_sha,
              "semantic_sha256": semantic_sha, "encode_device": args.device, "encode_precision": "fp32",
              "semantic_readout_device": "cpu", "semantic_readout_precision": "fp64",
              "semantic_train_sha256": hashlib.sha256(json.dumps(train, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
              "gate_selected_requests": len({row["request_id"] for row, use in zip(rows, selected, strict=True) if use}),
              "gate_selected_subtasks": sum(selected), "metrics": results}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
