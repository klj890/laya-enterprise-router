"""Frozen v3 evaluation statistics and final-action accounting."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from pathlib import Path
import random


KNOWN_GOLD_ACTIONS = ("retrieve", "skip", "clarify")
FAILURE_ACTIONS = {"abstain", "unsupported", "error", "timeout", "missing"}


def wilson_interval(successes, total, z=1.959963984540054):
    """Return a two-sided Wilson interval without using rounded estimates."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("requires 0 <= successes <= total")
    if total == 0:
        return {"status": "not_evaluable", "numerator": successes, "denominator": total,
                "estimate": None, "lower": None, "upper": None}
    estimate = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (estimate + z2 / (2 * total)) / denominator
    half = z * math.sqrt(estimate * (1 - estimate) / total + z2 / (4 * total * total)) / denominator
    return {"status": "ok", "numerator": successes, "denominator": total,
            "estimate": estimate, "lower": max(0.0, center - half),
            "upper": min(1.0, center + half)}


def _linear_quantile(values, quantile):
    if not values:
        raise ValueError("quantile requires values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def nearest_rank_percentile(values, percentile):
    """Return the sorted ceil(p*n) observation used by the frozen latency protocol."""
    if not values or not 0 < percentile <= 1:
        raise ValueError("requires values and 0 < percentile <= 1")
    ordered = sorted(values)
    return ordered[math.ceil(percentile * len(ordered)) - 1]


def ceil_to_five(value):
    return int(5 * math.ceil(float(value) / 5))


def cluster_bootstrap_interval(rows, numerator_key="numerator", denominator_key="denominator",
                               cluster_key="scenario_family_id", iterations=10_000,
                               seed=20_260_928, minimum_clusters=30,
                               minimum_valid_iterations=None, *, bounded=True, tail_probability=.025):
    """Bootstrap a ratio by resampling whole scenario families.

    Each row contributes integer/float numerator and denominator amounts. A sampled
    family carries all of its rows, so correlated subtasks never become independent
    bootstrap units. Set bounded=False for signed effects or costs per request.
    The tail probability applies to each end of the reported interval.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if not 0 < tail_probability < .5:
        raise ValueError("tail_probability must lie between zero and one half")
    groups = defaultdict(list)
    for row in rows:
        family = row.get(cluster_key)
        if not isinstance(family, str) or not family:
            raise ValueError(f"missing {cluster_key}")
        numerator = row.get(numerator_key)
        denominator = row.get(denominator_key)
        if (not isinstance(numerator, (int, float)) or not isinstance(denominator, (int, float))
                or not math.isfinite(numerator) or not math.isfinite(denominator) or denominator < 0):
            raise ValueError("bootstrap contributions must be finite with a nonnegative denominator")
        if bounded and (numerator < 0 or numerator > denominator):
            raise ValueError("requires 0 <= numerator <= denominator")
        groups[family].append((float(numerator), float(denominator)))

    families = sorted(groups)
    numerator = sum(value[0] for values in groups.values() for value in values)
    denominator = sum(value[1] for values in groups.values() for value in values)
    estimate = numerator / denominator if denominator else None
    minimum_valid_iterations = (math.ceil(iterations * .95) if minimum_valid_iterations is None
                                else minimum_valid_iterations)
    if len(families) < minimum_clusters or denominator == 0:
        return {"status": "insufficient_support", "clusters": len(families),
                "iterations": iterations, "valid_iterations": 0,
                "numerator": numerator, "denominator": denominator,
                "estimate": estimate, "lower": None, "upper": None,
                "method": "scenario_family_cluster_bootstrap_linear"}

    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        selected = [families[rng.randrange(len(families))] for _ in families]
        sample_numerator = sum(value[0] for family in selected for value in groups[family])
        sample_denominator = sum(value[1] for family in selected for value in groups[family])
        if sample_denominator:
            samples.append(sample_numerator / sample_denominator)
    status = "ok" if len(samples) >= minimum_valid_iterations else "insufficient_support"
    return {"status": status, "clusters": len(families), "iterations": iterations,
            "valid_iterations": len(samples), "numerator": numerator,
            "denominator": denominator, "estimate": estimate,
            "lower": _linear_quantile(samples, tail_probability) if status == "ok" else None,
            "upper": _linear_quantile(samples, 1 - tail_probability) if status == "ok" else None,
            "method": "scenario_family_cluster_bootstrap_linear", "seed": seed}


def _ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "estimate": numerator / denominator if denominator else None,
            "status": "ok" if denominator else "not_evaluable"}


def final_action_metrics(rows):
    """Compute final-action metrics while retaining every gold row in its denominator."""
    normalized = []
    for row in rows:
        gold = row.get("gold_action")
        if gold not in KNOWN_GOLD_ACTIONS:
            raise ValueError(f"unknown gold_action: {gold!r}")
        action = row.get("final_action") or "missing"
        normalized.append({**row, "gold_action": gold, "final_action": action})

    by_gold = {gold: [row for row in normalized if row["gold_action"] == gold]
               for gold in KNOWN_GOLD_ACTIONS}
    retrieve = by_gold["retrieve"]
    skip = by_gold["skip"]
    clarify = by_gold["clarify"]
    nonrag = skip + clarify
    fallback = [row for row in normalized if bool(row.get("fallback_used"))]
    unfinished = [row for row in normalized if (row["final_action"] in FAILURE_ACTIONS
                                                   or bool(row.get("unfinished")))]
    return {
        "retrieve_recall": _ratio(sum(row["final_action"] == "retrieve" for row in retrieve), len(retrieve)),
        "skip_correct": _ratio(sum(row["final_action"] in {"skip", "tool"} for row in skip), len(skip)),
        "skip_rag_misfire": _ratio(sum(row["final_action"] == "retrieve" for row in skip), len(skip)),
        "skip_wrong_clarify": _ratio(sum(row["final_action"] == "clarify" for row in skip), len(skip)),
        "clarify_recall": _ratio(sum(row["final_action"] == "clarify" for row in clarify), len(clarify)),
        "clarify_rag_misfire": _ratio(sum(row["final_action"] == "retrieve" for row in clarify), len(clarify)),
        "nonrag_rag_misfire": _ratio(sum(row["final_action"] == "retrieve" for row in nonrag), len(nonrag)),
        "fallback_rate": _ratio(len(fallback), len(normalized)),
        "unfinished_rate": _ratio(len(unfinished), len(normalized)),
    }


def gate_results(metrics, thresholds):
    """Compare unrounded metric estimates with frozen min/max thresholds."""
    results = {}
    for name, rule in thresholds.items():
        metric = metrics.get(name)
        estimate = metric.get("estimate") if metric else None
        if estimate is None:
            results[name] = {"passed": False, "reason": "not_evaluable"}
            continue
        if "minimum" in rule:
            passed = estimate >= rule["minimum"]
        elif "maximum" in rule:
            passed = estimate <= rule["maximum"]
        else:
            raise ValueError(f"threshold for {name} needs minimum or maximum")
        results[name] = {"passed": passed, "estimate": estimate, **rule}
    return results


def manifest_entry(root, path):
    """Return content-addressed metadata without dereferencing the recorded path."""
    root, path = Path(root).resolve(), Path(path)
    absolute = path if path.is_absolute() else root / path
    absolute = absolute.parent.resolve() / absolute.name
    relative = absolute.relative_to(root)
    real = absolute.resolve()
    digest = hashlib.sha256()
    with real.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": relative.as_posix(), "realpath": str(real), "bytes": real.stat().st_size,
            "sha256": digest.hexdigest(), "is_symlink": absolute.is_symlink()}


def build_freeze_manifest(root, paths, excluded=()):
    """Build a sorted manifest and explicitly exclude self-referential outputs."""
    root = Path(root).resolve()
    excluded_paths = {(Path(value) if Path(value).is_absolute() else root / value).resolve()
                      for value in excluded}
    entries = []
    for value in paths:
        path = Path(value) if Path(value).is_absolute() else root / value
        if path.resolve() in excluded_paths:
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        entries.append(manifest_entry(root, path))
    entries.sort(key=lambda row: row["path"])
    return entries
