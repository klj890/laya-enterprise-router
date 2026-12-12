"""Freeze an M0 raw-score rule on fit data and replay it on a fresh synthetic reserve."""

import argparse
import json
from pathlib import Path

import torch

from enterprise_router.candidate_calibration import certify_candidate_policy, fit_candidate_rank_policy
from enterprise_router.candidate_data import audit_requests
from enterprise_router.public_screen_runner import digest
from validate_cached_semantic_encoder import load_cached_model
from validate_candidate_m0 import CATALOG, SEEN, encode_request_features, fit_m0, request_panel, simulated_outcomes
from validate_m0_calibration_pipeline import ASSIGNMENTS, LIMITS, MODE, attach_outcomes, freeze_choices


RESERVE = ("calibration-cert", range(340, 460))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)

    train, fit, previous_cert, reserve = (list(request_panel([assignment])) for assignment in (*ASSIGNMENTS, RESERVE))
    # Preserve the pagination of the earlier embedding batches. The previous
    # certification texts carry no outcomes and are never scored by the readout.
    encoded_requests = [*train, *fit, *previous_cert, *reserve]
    audit_requests([*train, *fit, *({**row, "split": "validation"} for row in previous_cert), *reserve])
    model, tokenizer, encoder_sha, limit = load_cached_model(args.model, args.device)
    tokens, features = encode_request_features(model, tokenizer, limit, encoded_requests, args.device)
    train_outcomes, train_verifiers = simulated_outcomes(train, SEEN, tokens)
    predict, training, _ = fit_m0(train, train_outcomes, train_verifiers, features)
    fit_choices, reserve_choices = (freeze_choices(requests, predict) for requests in (fit, reserve))
    frozen_sources = {"m0_mode": MODE, "encoder_sha256": encoder_sha,
                      "train_sha256": digest(train), "train_outcomes_sha256": digest(train_outcomes),
                      "catalog_sha256": digest([CATALOG[name] for name in SEEN]),
                      "fit_score_packet_sha256": digest(fit_choices), "reserve_score_packet_sha256": digest(reserve_choices)}
    source_pin = digest(frozen_sources)
    fit_rows, fit_outcomes = attach_outcomes(fit, fit_choices, tokens, source_pin)
    policy = fit_candidate_rank_policy(fit_rows, {**LIMITS, "model_sha256": source_pin})
    policy_pin = digest(policy)
    reserve_rows, reserve_outcomes = attach_outcomes(reserve, reserve_choices, tokens, source_pin)
    result = certify_candidate_policy(fit_rows, reserve_rows, policy, expected_policy_sha256=policy_pin)
    if (digest(policy) != policy_pin or frozen_sources["reserve_score_packet_sha256"] != digest(reserve_choices)
            or result["threshold"] != policy["threshold"]):
        raise ValueError("Certification changed a frozen threshold or score packet")
    report = {"scope": "synthetic reserve; R1 raw scores and fixed fit-only cutoff; no final candidate certification",
              "device": str(next(model.parameters()).device), "encoder_precision": "fp32", "fit_device": "cpu", "fit_precision": "fp64",
              "score_sources": frozen_sources, "score_snapshot_sha256": source_pin, "training": training,
              "reserve_request_sha256": digest(reserve), "reserve_group_overlap_with_previous_cert": 0,
              "fit_outcomes": fit_outcomes, "reserve_outcomes": reserve_outcomes,
              "fitted_policy": policy, "policy_sha256": policy_pin, "certification": result}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
