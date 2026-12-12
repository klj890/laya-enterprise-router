"""Offline cost-constrained candidate selection over explicit estimates."""
from __future__ import annotations

from collections import Counter
import math

from .candidate_matrix import STATUSES
from .public_screen_runner import digest


def _valid_number(value, upper=None):
    return (type(value) in (int, float) and math.isfinite(value) and value >= 0
            and (upper is None or value <= upper))


def choose(estimates, *, quality_min, critical_max, latency_max_ms, currency):
    """Return the lowest expected total cost among configurations meeting prerequisites.

    The caller supplies the approved configurations, quality/risk estimates and
    an end-to-end cost and latency estimate in one operating point. This is an
    offline selector, with abstention for absent evidence.
    """
    if (not _valid_number(quality_min, 1) or not _valid_number(critical_max, 1)
            or not _valid_number(latency_max_ms) or not latency_max_ms
            or not isinstance(currency, str) or not currency.strip()):
        raise ValueError("Invalid selection constraints")
    seen = set()
    rejected = Counter()
    viable = []
    for row in estimates:
        identity = row["candidate_config_id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("Invalid or duplicate candidate configuration")
        seen.add(identity)
        quality, critical, latency, cost = (row[key] for key in (
            "quality_pass_probability", "critical_failure_probability", "total_latency_p95_ms", "expected_total_cost"))
        if any(value is not None and not _valid_number(value, upper)
               for value, upper in ((quality, 1), (critical, 1), (latency, None), (cost, None))):
            raise ValueError(f"Invalid estimate for {identity}")
        if None in (quality, critical, latency, cost):
            rejected["missing_estimate"] += 1
        elif row["currency"] != currency:
            rejected["currency_mismatch"] += 1
        elif quality < quality_min:
            rejected["quality_below_minimum"] += 1
        elif critical > critical_max:
            rejected["critical_risk_above_maximum"] += 1
        elif latency > latency_max_ms:
            rejected["latency_above_maximum"] += 1
        else:
            viable.append((cost, -quality, latency, identity))
    selected = min(viable) if viable else None
    return {"action": "select" if selected else "abstain", "candidate_config_id": selected[3] if selected else None,
            "eligible_count": len(viable), "rejected": dict(sorted(rejected.items()))}


def _measure_routes(routes, outcomes, *, currency, latency_max_ms):
    records = [outcomes.get((request, candidate)) for request, candidate in routes.items()]
    scored = [row["quality_pass"] for row in records if row is not None and row["quality_pass"] is not None]
    latencies = [row["timing"]["end_to_end_ms"] for row in records
                 if row is not None and row["timing"]["end_to_end_ms"] is not None]
    prices = [row["cost"]["amount"] for row in records if row is not None
              and row["cost"]["currency"] == currency and row["cost"]["amount"] is not None]
    total = len(routes)
    return {"requests": total, "unassigned": sum(candidate is None for candidate in routes.values()),
            "missing_outcomes": sum(row is None and candidate is not None
                                    for row, candidate in zip(records, routes.values(), strict=True)),
            "known_passes": sum(scored), "known_failures": len(scored) - sum(scored), "unscored": total - len(scored),
            "passed_among_scored": sum(scored) / len(scored) if scored else None,
            "all_request_pass_bounds": [sum(scored) / total, (sum(scored) + total - len(scored)) / total],
            "latency_measurements": len(latencies), "deadline_violations": sum(v > latency_max_ms for v in latencies),
            "priced_requests": len(prices), "sum_cost_if_all_requests_priced": math.fsum(prices) if len(prices) == total else None}


def _quality_bounds(row):
    if row is None or row["quality_pass"] is None:
        return 0, 1
    value = int(row["quality_pass"])
    return value, value


def replay_against_fixed(requests, estimates_by_request, outcomes, fixed_candidate, constraints):
    """Replay one frozen selection per request against independently recorded outcomes."""
    identities = {row["request_id"]: digest(row) for row in requests}
    if (not isinstance(fixed_candidate, str) or not fixed_candidate or not identities
            or len(identities) != len(requests) or identities.keys() != estimates_by_request.keys()):
        raise ValueError("Expected a unique frozen estimate set for every request")
    selected = {request: choose(estimates_by_request[request], **constraints)["candidate_config_id"]
                for request in identities}
    fixed = dict.fromkeys(identities, fixed_candidate)
    observed = {}
    for row in outcomes:
        request, candidate = row["request_id"], row["candidate_config_id"]
        key = (request, candidate)
        if (not isinstance(candidate, str) or not candidate or request not in identities
                or row["request_sha256"] != identities[request] or key in observed or row["status"] not in STATUSES
                or type(row["repeat_id"]) is not int or row["repeat_id"] != 0):
            raise ValueError(f"Outcome does not bind to a unique replay slot: {key}")
        quality = row["quality_pass"]
        cost, latency = row["cost"]["amount"], row["timing"]["end_to_end_ms"]
        if ((quality is not None and (row["status"] != "succeeded" or type(quality) is not bool))
                or (cost is not None and (not _valid_number(cost) or not row["price_version"] or not row["cost"]["currency"]))
                or (latency is not None and not _valid_number(latency))):
            raise ValueError(f"Outcome lacks safe quality or measurement fields: {key}")
        observed[key] = row
    paired_quality, paired_costs = [], []
    minimum_delta = maximum_delta = 0
    currency = constraints["currency"]
    for request, candidate in selected.items():
        left, right = observed.get((request, candidate)), observed.get((request, fixed_candidate))
        if candidate != fixed_candidate:
            left_min, left_max = _quality_bounds(left)
            right_min, right_max = _quality_bounds(right)
            minimum_delta += left_min - right_max
            maximum_delta += left_max - right_min
        if left is None or right is None or left["quality_pass"] is None or right["quality_pass"] is None:
            continue
        paired_quality.append(int(left["quality_pass"]) - int(right["quality_pass"]))
        if all(row["cost"]["currency"] == currency and row["cost"]["amount"] is not None for row in (left, right)):
            paired_costs.append(right["cost"]["amount"] - left["cost"]["amount"])
    return {"selected": _measure_routes(selected, observed, currency=currency, latency_max_ms=constraints["latency_max_ms"]),
            "fixed": _measure_routes(fixed, observed, currency=currency, latency_max_ms=constraints["latency_max_ms"]),
            "paired_quality_requests": len(paired_quality),
            "paired_pass_delta": sum(paired_quality) / len(paired_quality) if paired_quality else None,
            "all_request_pass_delta_bounds": [minimum_delta / len(selected), maximum_delta / len(selected)],
            "paired_priced_and_scored_requests": len(paired_costs),
            "paired_mean_recorded_cost_delta": math.fsum(paired_costs) / len(paired_costs) if paired_costs else None,
            "currency": currency}
