"""Evaluate paired, end-to-end candidate routing measurements offline."""
from __future__ import annotations

import math
import re

from .candidate_data import RELATIONS, connected_groups, group_digest
from .protocol import cluster_bootstrap_interval, nearest_rank_percentile
from .public_screen_runner import digest


ARMS = ("selected", "fixed")
COMPONENTS = ("router", "retrieval_and_tools", "first_generation", "verification", "retries", "escalation")
END_STATES = {"completed", "abstained", "timeout", "error"}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
PRIMARY_ENDPOINTS = ("quality_noninferiority", "minimum_savings")


def _number(value, maximum=None):
    return (type(value) in (int, float) and math.isfinite(value) and value >= 0
            and (maximum is None or value <= maximum))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_policy(policy):
    hashes = policy["arm_policy_sha256"]
    percentages = ("quality_min", "noninferiority_margin", "critical_failure_max", "deadline_violation_max",
                   "minimum_cost_saving")
    if (set(hashes) != set(ARMS) or any(not _text(value) or not SHA256.fullmatch(value) for value in hashes.values())
            or not _text(policy["rubric_sha256"]) or not SHA256.fullmatch(policy["rubric_sha256"])
            or not _text(policy["price_version"])
            or not _text(policy["currency"]) or not _number(policy["deadline_ms"]) or policy["deadline_ms"] == 0
            or any(not _number(policy[key], 1) for key in percentages)):
        raise ValueError("Invalid comparison policy")


def _clusters(requests):
    for request in requests:
        if (not _text(request.get("request_id")) or not _text(request.get("family_id"))
                or request.get("conversation_id") is not None and not _text(request["conversation_id"])):
            raise ValueError("Each paired request needs a request ID and family ID")
    # Requests linked by either relation travel together. Exact conversation
    # duplicates are also kept together by connected_groups.
    related = [{**row, **dict.fromkeys(key for key in RELATIONS if key not in ("family_id", "conversation_id")),
                "conversation_id": row.get("conversation_id")} for row in requests]
    return {row["request_id"]: group_digest(group) for group in connected_groups(related) for row in group}


def _record_cost(row, policy):
    components = row["cost_components"]
    if not isinstance(components, dict) or set(components) - set(COMPONENTS):
        raise ValueError("Unknown cost component")
    if any(value is not None and not _number(value) for value in components.values()):
        raise ValueError("Invalid cost component")
    if (row["currency"] != policy["currency"] or row["price_version"] != policy["price_version"]
            or any(components.get(key) is None for key in COMPONENTS)):
        return None
    return math.fsum(components.values())


def _bind_receipts(receipts, hashes, policy):
    recorded = {}
    for row in receipts:
        request, arm = row["request_id"], row["arm"]
        key = (request, arm)
        if (request not in hashes or arm not in ARMS or key in recorded
                or row["request_sha256"] != hashes[request] or row["policy_sha256"] != policy["arm_policy_sha256"][arm]):
            raise ValueError(f"Receipt is duplicate or mismatches a frozen request or arm: {key}")
        quality, critical, latency = row["quality_pass"], row["critical_failure"], row["end_to_end_ms"]
        if (row["status"] not in END_STATES
                or quality is not None and (type(quality) is not bool or row["status"] != "completed")
                or critical is not None and type(critical) is not bool
                or (quality is not None or critical is not None) and row["rubric_sha256"] != policy["rubric_sha256"]
                or latency is not None and not _number(latency)):
            raise ValueError(f"Invalid end-to-end measurement: {key}")
        recorded[key] = {"status": row["status"], "quality": quality, "critical": critical, "latency": latency,
                         "cost": _record_cost(row, policy)}
    return recorded


def _bound(value):
    return (0, 1) if value is None else (int(value), int(value))


def _request_hashes(requests):
    hashes = {row["request_id"]: digest(row) for row in requests}
    if not hashes or len(hashes) != len(requests):
        raise ValueError("Expected nonempty, unique requests")
    return hashes


def evaluate_economic_replay(requests, receipts, policy, *, primary_tail_probability=.025):
    """Compare two measured workflows on frozen requests, with no complete-case promotion.

    The caller supplies a frozen operating policy and verified end-to-end receipts.
    This evaluates a single paired comparison. Marginal intervals are descriptive;
    the economic gate uses paired lower endpoints and absolute point thresholds.
    """
    _validate_policy(policy)
    if not 0 < primary_tail_probability < .5:
        raise ValueError("Invalid primary tail probability")
    hashes = _request_hashes(requests)
    clusters = _clusters(requests)
    recorded = _bind_receipts(receipts, hashes, policy)

    def metric(numerators, denominators=None, *, bounded=True, tail_probability=.025):
        available = sum(value is not None for value in numerators.values())
        if available != len(hashes):
            return {"status": "incomplete", "observed_requests": available, "requests": len(hashes),
                    "estimate": None, "lower": None, "upper": None}
        interval = cluster_bootstrap_interval([
            {"scenario_family_id": clusters[request], "numerator": numerators[request],
             "denominator": 1 if denominators is None else denominators[request]} for request in sorted(hashes)
        ], bounded=bounded, tail_probability=tail_probability)
        return {**interval, "observed_requests": available, "requests": len(hashes)}

    arms = {}
    for arm in ARMS:
        rows = {request: recorded.get((request, arm), {}) for request in hashes}
        quality = {request: row.get("quality") for request, row in rows.items()}
        critical = {request: row.get("critical") for request, row in rows.items()}
        prices = {request: row.get("cost") for request, row in rows.items()}
        latencies = {request: row.get("latency") for request, row in rows.items()}
        measured_latencies = [value for value in latencies.values() if value is not None]
        deadline = {request: None if value is None else int(value > policy["deadline_ms"])
                    for request, value in latencies.items()}
        arms[arm] = {"values": quality, "prices": prices,
                     "summary": {"recorded": sum(bool(row) for row in rows.values()),
                                 "completed": sum(row.get("status") == "completed" for row in rows.values()),
                                 "abstained": sum(row.get("status") == "abstained" for row in rows.values()),
                                 "quality": metric({key: None if value is None else int(value) for key, value in quality.items()}),
                                 "critical_failure": metric({key: None if value is None else int(value) for key, value in critical.items()}),
                                 "deadline_violations": metric(deadline), "mean_cost": metric(prices, bounded=False),
                                 "p95_latency_ms": nearest_rank_percentile(measured_latencies, .95)
                                 if len(measured_latencies) == len(hashes) else None}}
    selected, fixed = arms["selected"], arms["fixed"]
    paired = {}
    cost_deltas = {}
    minimum = maximum = 0
    for request in hashes:
        left, right = selected["values"][request], fixed["values"][request]
        paired[request] = None if left is None or right is None else int(left) - int(right)
        first, second = selected["prices"][request], fixed["prices"][request]
        cost_deltas[request] = None if first is None or second is None else second - first
        low_left, high_left = _bound(left)
        low_right, high_right = _bound(right)
        minimum += low_left - high_right
        maximum += high_left - low_right
    delta = metric(paired, bounded=False, tail_probability=primary_tail_probability)
    savings = metric(cost_deltas, fixed["prices"], bounded=False, tail_probability=primary_tail_probability)
    arm_summary = {arm: row["summary"] for arm, row in arms.items()}
    tests = {}
    for name, measure, field, threshold, increasing in (
        ("quality_noninferiority", delta, "lower", -policy["noninferiority_margin"], True),
        ("minimum_savings", savings, "lower", policy["minimum_cost_saving"], True),
        ("absolute_quality", arm_summary["selected"]["quality"], "estimate", policy["quality_min"], True),
        ("critical_failure", arm_summary["selected"]["critical_failure"], "estimate", policy["critical_failure_max"], False),
        ("deadline", arm_summary["selected"]["deadline_violations"], "estimate", policy["deadline_violation_max"], False),
    ):
        value = measure[field]
        passed = None
        if measure["status"] == "ok":
            passed = value >= threshold if increasing else value <= threshold
        tests[name] = {"value": value, "threshold": threshold, "field": field, "passed": passed}
    decisions = [check["passed"] for check in tests.values()]
    status = "failed" if False in decisions else "insufficient_evidence" if None in decisions else "passed"
    return {"requests": len(hashes), "clusters": len(set(clusters.values())), "currency": policy["currency"],
            "request_set_sha256": digest(sorted(hashes.items())), "comparison_policy_sha256": digest(policy),
            "arms": arm_summary, "paired_quality_delta": delta,
            "all_request_quality_delta_bounds": [minimum / len(hashes), maximum / len(hashes)],
            "paired_cost_saving_fraction": savings, "economic_replay_gate": {"status": status, "tests": tests}}


def evaluate_finalist_replays(requests, receipts, policy):
    """Evaluate two frozen finalists against shared fixed-route observations.

    Bonferroni allocates the familywise level across both one-sided primary
    endpoints for both finalists. An incomplete arm keeps its allocation.
    """
    arm_hashes = policy["arm_policy_sha256"]
    family_alpha = policy["familywise_alpha"]
    if (not isinstance(arm_hashes, dict) or len(arm_hashes) != 3 or "fixed" not in arm_hashes
            or any(not _text(arm) or not _text(value) or not SHA256.fullmatch(value) for arm, value in arm_hashes.items())
            or len(set(arm_hashes.values())) != 3 or not _number(family_alpha, 1) or family_alpha in (0, 1)):
        raise ValueError("Expected two frozen finalists and a distinct fixed-route comparison")
    finalists = sorted(arm for arm in arm_hashes if arm != "fixed")
    request_set = digest(sorted(_request_hashes(requests).items()))
    if policy["request_set_sha256"] != request_set:
        raise ValueError("Request set differs from the frozen comparison policy")
    by_arm = {arm: [] for arm in arm_hashes}
    for row in receipts:
        arm = row["arm"]
        if arm not in by_arm:
            raise ValueError(f"Unregistered comparison arm: {arm}")
        by_arm[arm].append(row)

    tests = len(finalists) * len(PRIMARY_ENDPOINTS)
    tail_probability = family_alpha / tests
    reports = {}
    for name in finalists:
        comparison = {**policy, "arm_policy_sha256": {"selected": arm_hashes[name], "fixed": arm_hashes["fixed"]}}
        selected = [{**row, "arm": "selected"} for row in by_arm[name]]
        reports[name] = evaluate_economic_replay(requests, [*selected, *by_arm["fixed"]], comparison,
                                                 primary_tail_probability=tail_probability)

    gates = {name: report["economic_replay_gate"] for name, report in reports.items()}
    complete = all(check["passed"] is not None for gate in gates.values() for check in gate["tests"].values())
    return {"status": "evaluated" if complete else "insufficient_evidence", "request_set_sha256": request_set,
            "comparison_policy_sha256": digest(policy), "finalist_reports": reports,
            "passing_finalists": [name for name, gate in gates.items() if gate["status"] == "passed"],
            "multiplicity": {"method": "bonferroni_one_sided_percentile_cluster_bootstrap",
                             "familywise_alpha": family_alpha, "registered_primary_tests": tests,
                             "primary_endpoints": PRIMARY_ENDPOINTS, "lower_tail_probability": tail_probability}}
