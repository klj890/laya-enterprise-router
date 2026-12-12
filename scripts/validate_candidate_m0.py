"""Fit and replay the candidate M0 baseline in memory on a synthetic matrix."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from enterprise_router.candidate_data import audit_requests, connected_groups, group_digest
from enterprise_router.candidate_matrix import inspect_matrix
from enterprise_router.public_screen_runner import digest
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_task_evidence_mask import fit_relevance_scores


TYPES = ("plain", "strict_json", "read_tool")
CATALOG = {
    name: {"candidate_config_id": name, "capabilities": {"strict_json": structured, "read_tool": tool, "context_window": length},
           "input_price_per_million": price}
    for name, structured, tool, length, price in (
        ("small", False, False, 64, .15), ("json", True, False, 64, .3),
        ("tool", False, True, 64, .32), ("wide", True, True, 256, .8),
        ("new-structured", True, False, 256, .31), ("new-tool", False, True, 256, .35),
    )
}
SEEN = ("small", "json", "tool", "wide")
COLD = ("new-structured", "new-tool")


def request_panel(assignments=(("train", range(80)), ("validation", range(80, 100)))):
    texts = ("用一句话概括这份工作单说明。", "把这份记录转成字段固定的 JSON。", "读取只读面板上这个条目的实时状态。")
    for split, indices in assignments:
        for index in indices:
            identity = hashlib.sha256(f"synthetic-m0-object:{index}".encode()).hexdigest()[:10]
            family = f"work-{identity}"
            for offset, kind in enumerate(TYPES):
                length = int(identity[offset], 16) % 3
                context = "该条记录参考其他班组的交接说明。" * (6 * length)
                key = f"{family}-{offset}"
                yield {"request_id": key, "source_id": "synthetic-m0", "family_id": family,
                       "source_group_id": family, "conversation_id": family, "document_id": None, "repo_id": None,
                       "split": split, "task_type": kind, "language": "zh",
                       "state": [{"role": "user", "content": f"工作单号 {identity}。{context}{texts[offset]}"}]}


def numeric_metadata(configuration):
    capabilities = configuration["capabilities"]
    return [int(capabilities["strict_json"]), int(capabilities["read_tool"]), np.log2(capabilities["context_window"]) / 8]


def can_run(request, config, tokens):
    capabilities = config["capabilities"]
    return tokens <= capabilities["context_window"] and (request["task_type"] == "plain" or capabilities[request["task_type"]])


def simulated_outcomes(requests, candidates, tokens):
    outcomes, verifiers = [], []
    for request in requests:
        key = request["request_id"]
        expected = {"record": key, "accepted": True}
        verifiers.append({"request_id": key, "kind": "strict_json_exact_v1", "expected": expected})
        for identity in candidates:
            noise = int(digest(("fixture-v1", key, identity))[:8], 16) % 1000
            succeeded = noise >= 23
            quality = ((can_run(request, CATALOG[identity], tokens[key]) and noise >= 86) or noise >= 970) if succeeded else None
            outcomes.append({"request_id": key, "request_sha256": digest(request), "candidate_config_id": identity,
                             "repeat_id": 0, "status": "succeeded" if succeeded else "timeout", "quality_pass": quality,
                             "output": (json.dumps(expected) if quality else "{}") if succeeded else None,
                             "price_version": None, "cost": {"amount": None, "currency": None}})
    return outcomes, verifiers


def fit_m0(requests, outcomes, verifiers, request_features):
    if not requests or any(row["split"] != "train" for row in requests):
        raise ValueError("M0 fitting requires training requests only")
    observations = inspect_matrix(requests, outcomes, verifiers, {
        "allowed_request_splits": ["train"], "initial_repeat_count": 1, "candidate_ids": SEEN,
        "pilot_request_sample": {"target_train": 240, "target_validation": 0, "target_total": 240},
    })
    scored = [row for row in outcomes if type(row["quality_pass"]) is bool]
    if observations["replayed_quality_slots"] != len(scored):
        raise ValueError("A training label did not replay under the strict verifier")
    indexed = {row["request_id"]: row for row in requests}
    groups = {row["request_id"]: group_digest(group) for group in connected_groups(requests) for row in group}
    totals = defaultdict(lambda: [0, 0])
    per_group = defaultdict(lambda: [0, 0])
    for row in scored:
        request = indexed[row["request_id"]]
        key = (row["candidate_config_id"], request["task_type"])
        group_key = (*key, groups[row["request_id"]])
        for entry in (totals[key], per_group[group_key]):
            entry[0] += int(row["quality_pass"])
            entry[1] += 1

    def representation(request, config, mode, group=None):
        identity = config["candidate_config_id"]
        values = []
        if mode != "R0_id":
            values.extend(numeric_metadata(config))
        if mode in ("R2_profile", "R3_profile_id"):
            key = (identity, request["task_type"])
            passed, count = totals.get(key, (0, 0))
            if group is not None:
                own_p, own_n = per_group.get((*key, group), (0, 0))
                passed, count = passed - own_p, count - own_n
            values.extend((passed / count if count else 0, int(count > 0)))
        if mode in ("R0_id", "R3_profile_id"):
            values.extend(int(identity == known) for known in SEEN)
        request_vector = request_features[request["request_id"]]
        return np.concatenate((request_vector, values, np.outer(request_vector, values).ravel()))

    labels = np.asarray([row["quality_pass"] for row in scored], dtype=bool)
    models = {}
    for mode in ("R0_id", "R1_metadata", "R2_profile", "R3_profile_id"):
        features = np.stack([representation(indexed[row["request_id"]], CATALOG[row["candidate_config_id"]], mode,
                                            groups[row["request_id"]]) for row in scored])
        models[mode] = fit_relevance_scores(features, labels)

    def scores(evaluation, catalog):
        return {name: model(np.stack([representation(request, row, name) for request in evaluation for row in catalog]))
                .reshape(len(evaluation), len(catalog)) for name, model in models.items()}

    return scores, {"scored": len(scored), "unscored_or_missing": observations["expected_slots"] - len(scored),
                    "connected_groups": len(set(groups.values())), "profile_training": "subtract entire own connected group"}, totals


def evaluate(requests, candidates, outcomes, predicted, tokens, train_profile):
    result = {(row["request_id"], row["candidate_config_id"]): row["quality_pass"] for row in outcomes}
    decisions = defaultdict(list)

    def known_rate(name):
        passed, scored = map(sum, zip(*(train_profile.get((name, kind), (0, 0)) for kind in TYPES), strict=True))
        return passed / scored if scored else 0

    if tuple(candidates) == SEEN:
        fixed = max(candidates, key=lambda name: (known_rate(name), name))
        decisions["fixed_from_training"] = [fixed] * len(requests)
    for i, request in enumerate(requests):
        key = request["request_id"]
        viable = [name for name in candidates if can_run(request, CATALOG[name], tokens[key])]
        for name in candidates:
            decisions[f"always_{name}"].append(name)
        random_index = int(digest(("seed-73", key))[:8], 16) % len(candidates)
        decisions["random_seed_73"].append(candidates[random_index])
        decisions["metadata_rule"].append(min(viable, key=lambda name: (CATALOG[name]["input_price_per_million"], name)) if viable else None)
        for mode, values in predicted.items():
            decisions[mode].append(max(zip(values[i], candidates, strict=True))[1])
    summary = {}
    for name, selected in decisions.items():
        labels = [result.get((request["request_id"], choice)) for request, choice in zip(requests, selected, strict=True)]
        passed, unassigned = labels.count(True), selected.count(None)
        unscored = labels.count(None) - unassigned
        summary[name] = {"passes": passed, "unscored_selected": unscored, "unassigned": unassigned,
                         "choices": {choice: count for choice, count in Counter(selected).items() if choice is not None},
                         "all_request_automatic_pass_bounds": [passed, passed + unscored]}
    reference = [[result[request["request_id"], identity] for identity in candidates] for request in requests]
    oracle = sum(True in labels for labels in reference)
    unknown = sum(True not in labels and None in labels for labels in reference)
    return {"requests": len(requests), "routes": summary, "oracle_pass_bounds": [oracle, oracle + unknown]}


def rejection_checks(train, validation, train_outcomes, verifiers, features):
    scored = next(row for row in train_outcomes if type(row["quality_pass"]) is bool)
    checks = (
        ("held_out_request", validation[:1], [scored], "training requests only"),
        ("held_out_outcome", train, [{**scored, "request_id": validation[0]["request_id"]}], "unexpected outcome"),
        ("held_out_candidate", train, [{**scored, "candidate_config_id": COLD[0]}], "unexpected outcome"),
        ("inconsistent_label", train, [{**scored, "quality_pass": not scored["quality_pass"]}], "disagrees with verifier"),
    )
    results = []
    for name, source, rows, expected in checks:
        try:
            fit_m0(source, rows, verifiers, features)
        except ValueError as error:
            if expected not in str(error):
                raise
        else:
            raise ValueError(f"Expected fitting to reject {name}")
        results.append(name)
    return results


def encode_request_features(model, tokenizer, limit, requests, device):
    texts = ["\n".join(turn["content"] for turn in row["state"]) for row in requests]
    lengths = [len(row) for row in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    tokens = dict(zip((row["request_id"] for row in requests), lengths, strict=True))
    vectors = encoded(model, tokenizer, [(text, None) for text in texts], {}, device, limit).astype(np.float64)
    training_vectors = vectors[[row["split"] == "train" for row in requests]]
    mean = training_vectors.mean(axis=0)
    _, _, basis = np.linalg.svd(training_vectors - mean, full_matrices=False)
    reduced = (vectors - mean) @ basis[:12].T
    features = {row["request_id"]: np.concatenate((vector, [length / 128, *(int(row["task_type"] == kind) for kind in TYPES)]))
                for row, vector, length in zip(requests, reduced, lengths, strict=True)}
    return tokens, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    requests = list(request_panel())
    audit_requests(requests)
    train = [row for row in requests if row["split"] == "train"]
    validation = [row for row in requests if row["split"] == "validation"]
    model, tokenizer, weight_sha, limit = load_cached_model(args.model, args.device)
    tokens, features = encode_request_features(model, tokenizer, limit, requests, args.device)
    train_outcomes, train_verifiers = simulated_outcomes(train, SEEN, tokens)
    predict, training, profile = fit_m0(train, train_outcomes, train_verifiers, features)
    cases = {}
    for case, identities in (("seen_candidates_and_new_requests", SEEN), ("cold_candidates_and_new_requests", COLD)):
        configurations = [CATALOG[name] for name in identities]
        predictions = predict(validation, configurations)
        prices_changed = predict(validation, [{**row, "input_price_per_million": 99} for row in configurations])
        reordered = predict(validation, configurations[::-1])
        if any(not np.array_equal(values, prices_changed[mode]) or not np.allclose(values, reordered[mode][:, ::-1], atol=1e-12)
               for mode, values in predictions.items()):
            raise ValueError("Quality score depends on price or position")
        if identities == COLD and (any(candidate in COLD for candidate, _ in profile)
                                  or not np.allclose(predictions["R0_id"][:, 0], predictions["R0_id"][:, 1], atol=1e-12)):
            raise ValueError("Cold candidates leaked identity or profile data")
        outcomes, evaluation_verifiers = simulated_outcomes(validation, identities, tokens)
        audit = inspect_matrix(validation, outcomes, evaluation_verifiers, {
            "allowed_request_splits": ["validation"], "initial_repeat_count": 1, "candidate_ids": identities,
            "pilot_request_sample": {"target_train": 0, "target_validation": 60, "target_total": 60},
        })
        if audit["replayed_quality_slots"] != sum(row["quality_pass"] is not None for row in outcomes):
            raise ValueError("An evaluation label did not replay")
        cases[case] = {**evaluate(validation, identities, outcomes, predictions, tokens, profile),
                       "candidate_ids": identities, "price_and_order_invariant": True,
                       "outcomes_sha256": digest(outcomes), "replayed_quality_slots": audit["replayed_quality_slots"],
                       "expected_slots": audit["expected_slots"]}
    rejections = rejection_checks(train, validation, train_outcomes, train_verifiers, features)
    evidence = {"scope": "synthetic M0 smoke, fixed fixture outcomes; no real candidate quality claims",
                "training_ready_for_real_matrix": False, "encoder_sha256": weight_sha, "encoder_device": str(next(model.parameters()).device),
                "encoder_precision": "fp32", "readout_device": "cpu", "readout_precision": "fp64", "pca_components": 12,
                "train_sha256": digest(train), "train_outcomes_sha256": digest(train_outcomes), "train_requests": len(train),
                "validation_sha256": digest(validation), "training": training, "results": cases,
                "held_out_fitting_rejected": True, "fit_input_rejections": rejections, "cold_candidate_profiles": 0}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(evidence, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
