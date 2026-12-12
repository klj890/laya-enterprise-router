"""Send fitted M0 scores through isolated synthetic fit and certification stages."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from enterprise_router.candidate_calibration import certify_candidate_policy, fit_candidate_policy
from enterprise_router.candidate_data import audit_requests, connected_groups
from enterprise_router.candidate_matrix import inspect_matrix
from enterprise_router.public_screen_runner import digest
from validate_cached_semantic_encoder import load_cached_model
from validate_candidate_m0 import CATALOG, SEEN, encode_request_features, fit_m0, request_panel, simulated_outcomes


MODE = "R1_metadata"
ASSIGNMENTS = (("train", range(80)), ("calibration-fit", range(100, 220)), ("calibration-cert", range(220, 340)))
LIMITS = {"risk_max": .08, "coverage_min": .55, "familywise_alpha": .05}


def freeze_choices(requests, predict):
    scores = predict(requests, [CATALOG[identity] for identity in SEEN])[MODE]
    result = []
    for request, scores_row in zip(requests, scores, strict=True):
        score, candidate = max(zip(scores_row, SEEN, strict=True))
        result.append({"request_sha256": digest(request), "candidate_config_id": candidate, "score": float(score)})
    return result


def attach_outcomes(requests, choices, tokens, model_pin):
    if len(requests) != len(choices) or any(digest(row) != choice["request_sha256"]
                                           for row, choice in zip(requests, choices, strict=True)):
        raise ValueError("Frozen scores do not match this request set")
    rows, verifiers = simulated_outcomes(requests, SEEN, tokens)
    split = requests[0]["split"]
    audit = inspect_matrix(requests, rows, verifiers, {
        "allowed_request_splits": [split], "initial_repeat_count": 1, "candidate_ids": SEEN,
        "pilot_request_sample": {"target_train": 0, "target_validation": 0, "target_total": len(requests)},
    })
    known = sum(row["quality_pass"] is not None for row in rows)
    if audit["replayed_quality_slots"] != known:
        raise ValueError("Not every known calibration label replays")
    indexed = {(row["request_id"], row["candidate_config_id"]): row for row in rows}
    realized = [{**choice, "request": request, "model_sha256": model_pin,
                 "quality_pass": indexed[(request["request_id"], choice["candidate_config_id"])]["quality_pass"]}
                for request, choice in zip(requests, choices, strict=True)]
    return realized, {"requests": len(requests), "records": len(rows), "verified_records": known,
                      "selected_candidates": Counter(row["candidate_config_id"] for row in realized),
                      "selected_known_passes": sum(row["quality_pass"] is True for row in realized),
                      "selected_known_failures": sum(row["quality_pass"] is False for row in realized),
                      "selected_missing": sum(row["quality_pass"] is None for row in realized),
                      "selected_score_span": [min(row["score"] for row in realized), max(row["score"] for row in realized)]}


def min_observed_fit_risk_at_target_coverage(curve):
    points = [point for point in curve if point["covered_groups"] / point["groups"] >= LIMITS["coverage_min"]]
    if not points:
        return None
    point = min(points, key=lambda row: (row["groups_with_failure"] / row["covered_groups"], -row["covered_groups"]))
    return {**point, "known_failure_fraction_among_covered_groups": point["groups_with_failure"] / point["covered_groups"]}


def raw_threshold_diagnostic(fit_rows):
    indexed = {row["request"]["request_id"]: row for row in fit_rows}
    groups = [[indexed[request["request_id"]] for request in group]
              for group in connected_groups([row["request"] for row in fit_rows])]
    thresholds = sorted({row["score"] for row in fit_rows})
    points = []
    for threshold in thresholds:
        selected_groups = [[row["quality_pass"] for row in group if row["score"] >= threshold] for group in groups]
        selected_groups = [labels for labels in selected_groups if labels]
        points.append({"threshold": threshold, "groups": len(groups), "covered_groups": len(selected_groups),
                       "groups_with_failure": sum(False in labels for labels in selected_groups),
                       "groups_with_unknown_outcome": sum(None in labels for labels in selected_groups),
                       "accepted_requests": sum(map(len, selected_groups))})
    return {"thresholds_checked": len(thresholds), "best_at_coverage_floor": min_observed_fit_risk_at_target_coverage(points)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    requests = list(request_panel(ASSIGNMENTS))
    split_audit = audit_requests(requests)
    partitions = {split: [row for row in requests if row["split"] == split] for split, _ in ASSIGNMENTS}
    train = partitions["train"]
    model, tokenizer, weight_sha, limit = load_cached_model(args.model, args.device)
    tokens, features = encode_request_features(model, tokenizer, limit, requests, args.device)
    train_outcomes, train_verifiers = simulated_outcomes(train, SEEN, tokens)
    predict, training, _ = fit_m0(train, train_outcomes, train_verifiers, features)
    packets = {name: freeze_choices(partitions[name], predict) for name in ("calibration-fit", "calibration-cert")}
    score_source = {
        "mode": MODE, "encoder_sha256": weight_sha, "encoder_device": str(next(model.parameters()).device),
        "encoder_precision": "fp32", "readout_device": "cpu", "readout_precision": "fp64",
        "candidate_catalog_sha256": digest([CATALOG[name] for name in SEEN]),
        "selected_score_packet_hashes": {name: digest(packet) for name, packet in packets.items()},
        "training_sha256": digest(train), "training_outcomes_sha256": digest(train_outcomes),
        "m0_script_sha256": hashlib.sha256(Path(__file__).with_name("validate_candidate_m0.py").read_bytes()).hexdigest(),
    }
    # This hash binds a realized scorer packet on both known request sets. No
    # fitted coefficients, embedding arrays, or downstream outcomes are saved.
    scorer_snapshot_hash = digest(score_source)
    fit_rows, fit_evidence = attach_outcomes(partitions["calibration-fit"], packets["calibration-fit"], tokens, scorer_snapshot_hash)
    policy = fit_candidate_policy(fit_rows, {**LIMITS, "model_sha256": scorer_snapshot_hash})
    policy_pin = digest(policy)
    cert_rows, cert_evidence = attach_outcomes(partitions["calibration-cert"], packets["calibration-cert"], tokens, scorer_snapshot_hash)
    certification = certify_candidate_policy(fit_rows, cert_rows, policy, expected_policy_sha256=policy_pin)
    if (policy_pin != digest(policy) or certification["threshold"] != policy["threshold"]
            or any(digest(packet) != score_source["selected_score_packet_hashes"][name] for name, packet in packets.items())):
        raise ValueError("Reading outcomes modified a frozen scorer or policy")
    report = {"scope": "fitted M0 scores with synthetic candidate outcomes; offline fit and cert, no real calibration",
              "split_counts": split_audit["split_counts"], "connected_groups": split_audit["connected_group_count"],
              "scorer_snapshot_sha256": scorer_snapshot_hash, "score_source": score_source, "training": training,
              "fit_score_evidence": fit_evidence, "cert_score_evidence": cert_evidence, "fitted_policy": policy,
              "minimum_known_fit_risk_at_coverage_floor": min_observed_fit_risk_at_target_coverage(policy["fit_curve"]),
              "raw_fit_only_threshold_diagnostic": raw_threshold_diagnostic(fit_rows),
              "frozen_policy_sha256": policy_pin, "certification": certification}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
