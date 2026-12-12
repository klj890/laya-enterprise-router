"""Replay candidate calibration, risk certification, and data isolation on synthetic groups."""

import argparse
import json
from pathlib import Path

from enterprise_router.candidate_calibration import certify_candidate_policy, fit_candidate_policy
from enterprise_router.public_screen_runner import digest


PROTOCOL = {"model_sha256": digest("synthetic frozen candidate selector v1"),
            "risk_max": .08, "coverage_min": .55, "familywise_alpha": .05}


def panel(split):
    for family_index in range(120):
        family = f"fictional-{split}-{family_index}"
        for offset in range(2):
            key = f"{family}-{offset}"
            request = {"request_id": key, "source_id": "fictional-calibration", "family_id": family,
                       "conversation_id": family, "source_group_id": family, "document_id": None, "repo_id": None,
                       "split": split, "task_type": "synthetic", "language": "zh",
                       "state": [{"role": "user", "content": f"合成待评请求 {key}。"}]}
            confident = family_index < 84
            raw = 1.5 + .02 * (family_index % 5) if confident else -.2 + .03 * (family_index % 7)
            if confident:
                quality = split == "calibration-cert" or not (family_index in (2, 7) and offset == 0)
            else:
                quality = (family_index + offset) % 3 == 0
            yield {"request": request, "request_sha256": digest(request), "model_sha256": PROTOCOL["model_sha256"],
                   "candidate_config_id": "synthetic-route", "score": raw, "quality_pass": quality}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    fit, certification = list(panel("calibration-fit")), list(panel("calibration-cert"))
    policy = fit_candidate_policy(fit, PROTOCOL)
    pin = digest(policy)
    low_risk = [{**row, "quality_pass": True} if row["score"] >= -.05 else row for row in certification]
    failures = [{**row, "quality_pass": False} if index < 24 and index % 2 == 0 else row
                for index, row in enumerate(certification)]
    incomplete = [{**certification[0], "quality_pass": None}, *certification[1:]]
    outcomes = {name: certify_candidate_policy(fit, rows, policy, expected_policy_sha256=pin)
                for name, rows in (("complete_low_risk", low_risk), ("point_below_risk_limit", certification),
                                   ("verified_excess_risk", failures), ("accepted_missing_outcome", incomplete))}
    if [row["status"] for row in outcomes.values()] != ["passed", "failed", "failed", "insufficient_evidence"]:
        raise ValueError("Calibration smoke missed an expected terminal status")
    if any(row["threshold"] != policy["threshold"] for row in outcomes.values()) or digest(policy) != pin:
        raise ValueError("Certification changed the fit policy")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"scope": "synthetic calibration and model-score fixtures only", "frozen_policy": policy,
                   "policy_sha256": pin, "certification": outcomes}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
