"""Recompute the two project development stop gates without reading independent evaluation data."""

import argparse
import json
from pathlib import Path

from audit_routing_development_gates import audit, read, reference_rows
from enterprise_router.candidate_matrix import inspect_matrix
from enterprise_router.public_screen_runner import digest
from replay_candidate_baselines import replay_archive


ARCHIVES = (
    ("e3-mps-rebuild-2026-11-29", "short-validation-comparison.json", "long-validation-comparison.json"),
    ("long-mixed-training-2026-11-29", "short-validation.json", "long-validation.json"),
    ("long-coverage-training-2026-11-29", "short-validation.json", "long-validation.json"),
)


def archived_router_results(root, evidence):
    outputs = {}
    for folder, short_file, long_file in ARCHIVES:
        short, short_sha = read(evidence / folder / short_file)
        long, long_sha = read(evidence / folder / long_file)
        short_reference = reference_rows(root / "data-v3/validation.jsonl", short["sha256"])
        long_reference = reference_rows(root / "data-v3-long/validation.jsonl", long["data_sha256"])
        result = audit(short, long, short_reference, long_reference)
        outputs[result["checkpoint"]] = {
            "evidence_sha256": {"short": short_sha, "long": long_sha},
            "checkpoint_identity": result["checkpoint_identity"]["status"],
            "short_truncated_rows": result["short_truncated_rows"],
            "failed_quality_gates": result["failed_quality_gates"],
            "raw_quality_and_artifact_identity_passed": result["raw_quality_and_artifact_identity_passed"],
        }
    return outputs


def candidate_gap_replay(minimum):
    candidates = ("fixture-small", "fixture-large")
    requests = [
        {"request_id": f"{split}-{index}", "source_id": "synthetic", "split": split,
         "language": "zh", "task_type": "extraction", "state": [{"role": "user", "content": f"回传索引{split}-{index}。"}],
         "family_id": f"{split}-{index}", "source_group_id": f"{split}-{index}", "conversation_id": None,
         "document_id": None, "repo_id": None}
        for split, size in (("train", 4), ("validation", 8)) for index in range(size)
    ]
    policy = {"allowed_request_splits": ["train", "validation"], "initial_repeat_count": 2, "candidate_ids": candidates,
              "pilot_request_sample": {"target_train": 4, "target_validation": 8, "target_total": 12}}
    verifiers = [{"request_id": req["request_id"], "kind": "strict_json_exact_v1", "expected": {"number": 7}} for req in requests]
    outcomes = []
    for row in requests:
        index = int(row["request_id"].split("-")[-1])
        for repeat in (0, 1):
            unknown = row["split"] == "validation" and index >= (6 if repeat == 0 else 4)
            success = row["split"] == "train" or index < 3
            for candidate in candidates:
                if unknown and candidate == candidates[0]:
                    continue
                status = "timeout" if unknown else "succeeded"
                output = None if unknown else '{"number":7}' if success else '{"number":9}'
                outcomes.append({"request_id": row["request_id"], "request_sha256": digest(row), "candidate_config_id": candidate,
                                 "repeat_id": repeat, "status": status, "output": output, "quality_pass": None if unknown else success,
                                 "cost": {"amount": None, "currency": None}, "price_version": None})
    result = inspect_matrix(requests, outcomes, verifiers, policy, minimum_oracle_rate=minimum)
    result["input_sha256"] = digest([requests, outcomes, verifiers, policy])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    root = Path(__file__).resolve().parents[1]
    evidence = root / "reports/evidence"
    historical = replay_archive(root)
    gaps = candidate_gap_replay(historical["oracle_gate"]["required_rate"])
    validation = gaps["oracle_quality_bounds"]["validation"]
    if [row["quality_floor"]["status"] for row in validation] != [
            "infeasible_even_if_unscored_pass", "incomplete_quality_evidence"]:
        raise ValueError("Synthetic incomplete-matrix controls did not separate outcomes")
    result = {
        "scope": "local archived and synthetic development audits; no independent datasets, model launches or authorization decisions",
        "archived_router_runs": archived_router_results(root, evidence),
        "candidate_public_screening_archive": historical,
        "candidate_missing_data_smoke": gaps,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
