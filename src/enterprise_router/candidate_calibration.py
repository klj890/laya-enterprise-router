"""Offline calibration and independent group risk checks for frozen selected routes."""

from collections import defaultdict
import math
import re
import statistics

from .candidate_data import audit_requests, connected_groups, group_digest
from .public_screen_runner import digest


FROZEN_HASH = re.compile(r"[0-9a-f]{64}\Z")
THRESHOLDS = tuple(index / 20 for index in range(21))
SLOPES = tuple(index / 4 for index in range(33))


def _valid_rate(value):
    return type(value) in (int, float) and 0 < value < 1


def _read(rows, split, model_sha):
    indexed = {}
    for row in rows:
        request = row["request"]
        key = request["request_id"]
        score, label, candidate = row["score"], row["quality_pass"], row["candidate_config_id"]
        if (key in indexed or request["split"] != split or row["request_sha256"] != digest(request)
                or row["model_sha256"] != model_sha):
            raise ValueError(f"Score row does not match the frozen model, split, or request: {key}")
        if (score is not None and (type(score) not in (int, float) or not math.isfinite(score))
                or label is not None and type(label) is not bool
                or score is not None and (not isinstance(candidate, str) or not candidate.strip())
                or score is None and (candidate is not None or label is not None)):
            raise ValueError(f"Invalid candidate score or label: {key}")
        indexed[key] = row
    if not indexed:
        raise ValueError(f"Empty {split}")
    audit_requests([row["request"] for row in indexed.values()])
    return [indexed[key] for key in sorted(indexed)]


def _sigmoid(value):
    term = math.exp(-abs(value))
    return 1 / (1 + term) if value >= 0 else term / (1 + term)


def _loss(logit, quality):
    signed = -logit if quality else logit
    return max(signed, 0) + math.log1p(math.exp(-abs(signed)))


def _calibrator(rows):
    pairs = [(row["score"], row["quality_pass"]) for row in rows if row["quality_pass"] is not None]
    if not pairs or len({quality for _, quality in pairs}) != 2:
        raise ValueError("Calibration fitting needs verified examples of both quality labels")
    raw = [score for score, _ in pairs]
    mean, scale = statistics.mean(raw), statistics.pstdev(raw) or 1.0
    scaled = [((score - mean) / scale, quality) for score, quality in pairs]
    prevalence = sum(quality for _, quality in pairs) / len(pairs)
    best = None
    for slope in SLOPES:
        adjusted = [(slope * score, quality) for score, quality in scaled]
        lower = -40 - max(score for score, _ in adjusted)
        upper = 40 - min(score for score, _ in adjusted)
        for _ in range(45):
            middle = (lower + upper) / 2
            probability = math.fsum(_sigmoid(score + middle) for score, _ in adjusted) / len(adjusted)
            if probability < prevalence:
                lower = middle
            else:
                upper = middle
        intercept = (lower + upper) / 2
        nll = math.fsum(_loss(score + intercept, label) for score, label in adjusted) / len(adjusted)
        value = (nll, slope, intercept)
        if best is None or value < best:
            best = value
    return {"mean": mean, "scale": scale, "slope": best[1], "intercept": best[2]}


def _calibrated_logit(score, model):
    return model["intercept"] + model["slope"] * (score - model["mean"]) / model["scale"]


def _metrics(rows, model):
    pairs = [(_calibrated_logit(row["score"], model) if model else row["score"], row["quality_pass"])
             for row in rows if row["quality_pass"] is not None]
    if not pairs:
        return {"scored": 0, "nll": None, "brier": None, "ece_10": None}
    bins = defaultdict(list)
    for logit, label in pairs:
        probability = _sigmoid(logit)
        bins[min(9, int(10 * probability))].append(probability - label)
    nll = math.fsum(_loss(logit, label) for logit, label in pairs)
    brier = math.fsum(error ** 2 for bucket in bins.values() for error in bucket)
    ece = math.fsum(abs(math.fsum(bucket)) for bucket in bins.values())
    return {"scored": len(pairs), "nll": nll / len(pairs), "brier": brier / len(pairs), "ece_10": ece / len(pairs)}


def _group_observations(rows, model, *, raw=False):
    requests = [row["request"] for row in rows]
    by_request = {row["request"]["request_id"]: row for row in rows}
    groups = {}
    for group in connected_groups(requests):
        items = [by_request[request["request_id"]] for request in group]
        groups[group_digest(group)] = [(row["score"] if raw else _sigmoid(_calibrated_logit(row["score"], model)), row["quality_pass"])
                                       for row in items if row["score"] is not None]
    return groups


def _coverage(groups, threshold, *, count_unresolved=False):
    selected = [[quality for probability, quality in group if threshold is not None and probability >= threshold]
                for group in groups.values()]
    selected = [labels for labels in selected if labels]
    outcome = {"groups": len(groups), "covered_groups": len(selected),
               "groups_with_failure": sum(False in labels for labels in selected),
               "groups_with_unknown_outcome": sum(None in labels for labels in selected),
               "accepted_requests": sum(map(len, selected)),
               "known_accepted_failures": sum(labels.count(False) for labels in selected)}
    if count_unresolved:
        outcome["groups_with_failure_or_unknown"] = sum(False in labels or None in labels for labels in selected)
    return outcome


def _fit_rows(rows, preregistered):
    model_sha = preregistered["model_sha256"]
    if (not isinstance(model_sha, str) or FROZEN_HASH.fullmatch(model_sha) is None
            or any(not _valid_rate(preregistered[key]) for key in ("risk_max", "coverage_min", "familywise_alpha"))):
        raise ValueError("Invalid frozen model or risk protocol")
    return _read(rows, "calibration-fit", model_sha)


def fit_candidate_policy(rows, preregistered):
    rows = _fit_rows(rows, preregistered)
    model = _calibrator(rows)
    groups = _group_observations(rows, model)
    curve = [{"threshold": threshold, **_coverage(groups, threshold)} for threshold in THRESHOLDS]
    viable = [row for row in curve if row["covered_groups"] / row["groups"] >= preregistered["coverage_min"]
              and not row["groups_with_unknown_outcome"]
              and row["groups_with_failure"] / row["covered_groups"] <= preregistered["risk_max"]]
    threshold = max(viable, key=lambda row: (row["covered_groups"], row["accepted_requests"], row["threshold"]))["threshold"] if viable else None
    return {"policy_version": 1, "deployment_ready": False, "protocol": preregistered, "calibrator": model,
            "threshold": threshold, "fit_sha256": digest(rows), "fit_requests": len(rows),
            "fit_metrics": {"raw_sigmoid": _metrics(rows, None), "calibrated": _metrics(rows, model)}, "fit_curve": curve}


def fit_candidate_rank_policy(rows, preregistered):
    """Fit a selective raw-score cutoff, treating unresolved groups as at risk for fitting."""
    rows = _fit_rows(rows, preregistered)
    groups = _group_observations(rows, None, raw=True)
    thresholds = sorted({row["score"] for row in rows if row["score"] is not None})
    best = None
    for threshold in thresholds:
        point = _coverage(groups, threshold, count_unresolved=True)
        covered = point["covered_groups"]
        if (covered / point["groups"] < preregistered["coverage_min"]
                or point["groups_with_failure_or_unknown"] / covered > preregistered["risk_max"]):
            continue
        rank = (covered, point["accepted_requests"], threshold)
        if best is None or rank > best[0]:
            best = (rank, point)
    return {"policy_version": 1, "deployment_ready": False, "protocol": preregistered, "calibrator": None,
            "score_mode": "raw_rank", "threshold": best[0][2] if best else None, "fit_sha256": digest(rows),
            "fit_requests": len(rows), "thresholds_checked": len(thresholds), "selected_fit_point": best[1] if best else None}


def _tail(at_least, total, probability):
    log_terms = [math.lgamma(total + 1) - math.lgamma(k + 1) - math.lgamma(total - k + 1)
                 + k * math.log(probability) + (total - k) * math.log1p(-probability)
                 for k in range(at_least, total + 1)]
    return math.fsum(math.exp(term) for term in log_terms)


def _exact_lower(successes, total, alpha):
    if successes == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        if _tail(successes, total, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def certify_candidate_policy(fit_rows, cert_rows, fitted, *, expected_policy_sha256):
    if digest(fitted) != expected_policy_sha256 or fitted["policy_version"] != 1:
        raise ValueError("Calibration policy differs from the independently pinned hash")
    protocol = fitted["protocol"]
    train = _read(fit_rows, "calibration-fit", protocol["model_sha256"])
    cert = _read(cert_rows, "calibration-cert", protocol["model_sha256"])
    if digest(train) != fitted["fit_sha256"]:
        raise ValueError("Calibration fit evidence differs from the frozen policy")
    audit_requests([row["request"] for row in [*train, *cert]])
    model, threshold = fitted["calibrator"], fitted["threshold"]
    raw = fitted.get("score_mode") == "raw_rank"
    observed = _coverage(_group_observations(cert, model, raw=raw), threshold, count_unresolved=raw)
    # Each connected group contributes once. Report conditional family risk
    # and family coverage. The two one-sided bounds share the alpha budget.
    alpha = protocol["familywise_alpha"] / 2
    covered = observed["covered_groups"]
    coverage_lower = _exact_lower(covered, observed["groups"], alpha)
    risk_upper = (1 - _exact_lower(covered - observed["groups_with_failure"], covered, alpha)
                  if covered and not observed["groups_with_unknown_outcome"] else None)
    status = "insufficient_evidence"
    if risk_upper is not None:
        status = "passed" if risk_upper <= protocol["risk_max"] and coverage_lower >= protocol["coverage_min"] else "failed"
    report = {"status": status, "policy_sha256": expected_policy_sha256, "cert_sha256": digest(cert), "threshold": threshold,
            **observed, "requests": len(cert), "request_coverage": observed["accepted_requests"] / len(cert),
            "covered_group_risk_upper": risk_upper, "group_coverage_lower": coverage_lower,
            "one_sided_alpha_per_bound": alpha}
    if raw:
        report["risk_upper_if_all_missing_succeeded"] = (1 - _exact_lower(covered - observed["groups_with_failure"], covered, alpha)
                                                          if covered else None)
        report["risk_upper_if_all_missing_failed"] = (1 - _exact_lower(covered - observed["groups_with_failure_or_unknown"], covered, alpha)
                                                       if covered else None)
    else:
        report["cert_metrics"] = {"raw_sigmoid": _metrics(cert, None), "calibrated": _metrics(cert, model)}
    return report
