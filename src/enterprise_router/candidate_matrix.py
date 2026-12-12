"""Readiness audit for a request-by-candidate result matrix."""
from __future__ import annotations

from collections import Counter
import math

from .candidate_data import audit_requests
from .pilot_verifiers import verify_output
from .public_screen_runner import digest


STATUSES = {"not_run", "succeeded", "execution_error", "unsupported", "timeout",
            "rate_limited", "transport_error", "evaluation_pending"}


def _quality_oracle_bounds(indexed, candidates, repeats, scored, minimum):
    by_split = {}
    for request_id, row in indexed.items():
        by_split.setdefault(row["split"], []).append(request_id)
    bounds = {}
    for split, request_ids in sorted(by_split.items()):
        observed = []
        for repeat in range(repeats):
            confirmed, possible, fully_scored = 0, 0, 0
            for request_id in request_ids:
                quality = [scored.get((request_id, candidate, repeat)) for candidate in candidates]
                success = any(value is True for value in quality)
                unresolved = any(value is None for value in quality)
                confirmed += success
                possible += success or unresolved
                fully_scored += not unresolved
            count = len(request_ids)
            record = {"repeat_id": repeat, "requests": count, "oracle_lower_passes": confirmed,
                      "oracle_upper_passes": possible, "fully_scored_requests": fully_scored}
            if minimum is not None:
                if possible / count < minimum:
                    status = "infeasible_even_if_unscored_pass"
                elif fully_scored != count:
                    status = "incomplete_quality_evidence"
                else:
                    status = "quality_floor_met_on_complete_matrix"
                record["quality_floor"] = {"minimum": minimum, "status": status}
            observed.append(record)
        bounds[split] = observed
    return bounds


def inspect_matrix(requests, outcomes, verifiers, execution_policy, *, minimum_oracle_rate=None):
    """Bind measured outcomes to requests without mapping execution gaps to quality labels."""
    if minimum_oracle_rate is not None and (
            type(minimum_oracle_rate) not in (int, float) or not math.isfinite(minimum_oracle_rate)
            or not 0 < minimum_oracle_rate <= 1):
        raise ValueError("Invalid minimum oracle quality rate")
    audit = audit_requests(requests)
    indexed = {row["request_id"]: row for row in requests}
    verifier_by_request = {row["request_id"]: row for row in verifiers}
    if len(verifier_by_request) != len(verifiers) or not verifier_by_request.keys() <= indexed.keys():
        raise ValueError("Duplicate or unknown verifier request")
    allowed_splits = set(execution_policy["allowed_request_splits"])
    if any(row["split"] not in allowed_splits for row in requests):
        raise ValueError("Matrix contains a held-out request")
    repeats = execution_policy["initial_repeat_count"]
    candidates = execution_policy["candidate_ids"]
    if type(repeats) is not int or repeats < 1 or not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("Invalid execution policy")
    slots = {(request_id, candidate, repeat) for request_id in indexed for candidate in candidates
             for repeat in range(repeats)}
    seen, scored = set(), {}
    counts = Counter()
    measured_cost = 0
    for row in outcomes:
        key = (row["request_id"], row["candidate_config_id"], row["repeat_id"])
        if key not in slots or key in seen or type(row["repeat_id"]) is not int:
            raise ValueError(f"Duplicate or unexpected outcome: {key}")
        seen.add(key)
        if row["request_sha256"] != digest(indexed[key[0]]):
            raise ValueError(f"Outcome request hash differs: {key}")
        if row["status"] not in STATUSES:
            raise ValueError(f"Unknown outcome status: {key}")
        success = row["status"] == "succeeded"
        declared = row["quality_pass"]
        if not success and declared is not None:
            raise ValueError(f"Execution gap cannot carry a quality label: {key}")
        if success and (not isinstance(row["output"], str)
                        or declared is not None and type(declared) is not bool):
            raise ValueError(f"Invalid completed outcome: {key}")
        finish_reason = row.get("finish_reason")
        truncated = row.get("truncated", finish_reason == "length")
        if (finish_reason is not None and (not isinstance(finish_reason, str) or not finish_reason.strip())
                or type(truncated) is not bool or (finish_reason == "length" and not truncated)):
            raise ValueError(f"Invalid termination evidence: {key}")
        counts[row["status"]] += 1
        verifier = verifier_by_request.get(key[0])
        if success and verifier and type(declared) is bool:
            replayed = verify_output(row["output"], verifier, truncated=truncated)
            if replayed["status"] in ("pass", "fail"):
                if (replayed["status"] == "pass") != declared:
                    raise ValueError(f"Quality label disagrees with verifier: {key}")
                scored[key] = declared
        cost = row["cost"]["amount"]
        if cost is not None:
            if (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0
                    or not row["price_version"] or not row["cost"]["currency"]):
                raise ValueError(f"Invalid measured cost: {key}")
            measured_cost += 1

    targets = execution_policy["pilot_request_sample"]
    scope_matches = (
        audit["split_counts"].get("train", 0) == targets["target_train"]
        and audit["split_counts"].get("validation", 0) == targets["target_validation"]
        and len(requests) == targets["target_total"]
    )
    return {
        "requests": len(requests), "split_counts": audit["split_counts"],
        "matches_frozen_pilot_size": scope_matches, "expected_slots": len(slots),
        "recorded_slots": len(seen), "missing_slots": len(slots - seen),
        "replayed_quality_slots": len(scored), "measured_cost_slots": measured_cost,
        "missing_verifier_requests": len(indexed.keys() - verifier_by_request.keys()),
        "execution_status": dict(sorted(counts.items())),
        "all_quality_labels_replayable": bool(slots) and slots == scored.keys(),
        "all_costs_recorded": bool(slots) and len(slots) == measured_cost,
        "oracle_quality_bounds": _quality_oracle_bounds(indexed, candidates, repeats, scored, minimum_oracle_rate),
        "scope": "matrix structure and strict verifier replay; does not authorize training",
    }
