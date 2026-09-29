"""Versioned three-action confidence policy and deterministic calibration split."""
from __future__ import annotations

from collections import defaultdict
import itertools
import math

from .protocol import final_action_metrics, gate_results
from .runtime import LABELS


POLICY_THRESHOLDS = {
    "retrieve_recall": {"minimum": .95},
    "skip_correct": {"minimum": .90},
    "skip_rag_misfire": {"maximum": .10},
    "skip_wrong_clarify": {"maximum": .10},
    "clarify_recall": {"minimum": .90},
    "clarify_rag_misfire": {"maximum": .10},
    "nonrag_rag_misfire": {"maximum": .10},
    "fallback_rate": {"maximum": .10},
    "unfinished_rate": {"maximum": .10},
}


def split_calibration_rows(rows):
    """Split complete scenario families 50/50, balanced by domain and action."""
    by_domain = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_domain[row["domain"]][row["scenario_family_id"]].append(row)
    temperature_rows, policy_rows = [], []
    for domain in sorted(by_domain):
        families = sorted(by_domain[domain].items())
        if len(families) % 2:
            raise ValueError(f"Calibration domain {domain} has odd family count")
        midpoint = len(families) // 2
        for _, family_rows in families[:midpoint]:
            temperature_rows.extend(family_rows)
        for _, family_rows in families[midpoint:]:
            policy_rows.extend(family_rows)
    if len(temperature_rows) != len(policy_rows):
        raise ValueError("Calibration halves must have equal row counts")
    temp_families = {row["scenario_family_id"] for row in temperature_rows}
    policy_families = {row["scenario_family_id"] for row in policy_rows}
    if temp_families & policy_families:
        raise ValueError("Calibration family leaked across temperature/policy halves")
    return temperature_rows, policy_rows


def apply_confidence_policy(probability_row, policy, model_choice=None):
    scores = [float(value) for value in probability_row]
    if len(scores) != len(LABELS) or not all(math.isfinite(value) for value in scores):
        raise ValueError("Expected three finite probabilities")
    if policy.get("version") != 3:
        raise ValueError("Unsupported confidence policy version")
    predicted = (LABELS.index(model_choice) if model_choice is not None
                 else max(range(len(scores)), key=scores.__getitem__))
    action = LABELS[predicted]
    threshold = float(policy["action_thresholds"][action])
    return action if scores[predicted] >= threshold else "abstain"


def _threshold_grid():
    # Frozen before E0; intentionally coarse to limit calibration search degrees of freedom.
    return tuple(value / 20 for value in range(21)) + (1.000001,)


def choose_confidence_policy(probabilities, labels):
    """Choose one global threshold per action using only the policy half."""
    rows = [[float(value) for value in row] for row in probabilities]
    labels = [int(value) for value in labels]
    if len(rows) != len(labels) or not rows:
        raise ValueError("Non-empty probabilities and labels of equal length required")
    if any(label not in range(len(LABELS)) for label in labels):
        raise ValueError("Unknown label index")
    choices = [max(range(len(row)), key=row.__getitem__) for row in rows]
    best = None
    for thresholds in itertools.product(_threshold_grid(), repeat=len(LABELS)):
        outcomes = []
        for row, label, predicted in zip(rows, labels, choices):
            accepted = row[predicted] >= thresholds[predicted]
            outcomes.append({
                "gold_action": LABELS[label],
                "final_action": LABELS[predicted] if accepted else "abstain",
                "fallback_used": False,
                "unfinished": not accepted,
            })
        metrics = final_action_metrics(outcomes)
        gates = gate_results(metrics, POLICY_THRESHOLDS)
        passed_count = sum(item["passed"] for item in gates.values())
        all_passed = passed_count == len(gates)
        correct = sum(row["gold_action"] == row["final_action"] for row in outcomes)
        covered = sum(row["final_action"] != "abstain" for row in outcomes)
        rank = (all_passed, passed_count, correct, covered,
                tuple(-value for value in thresholds))
        if best is None or rank > best[0]:
            best = (rank, thresholds, metrics, gates)
    _, thresholds, metrics, gates = best
    return {
        "version": 3,
        "status": "gate_passing" if all(item["passed"] for item in gates.values())
                  else "exploratory_not_gate_passing",
        "actions": list(LABELS),
        "action_thresholds": dict(zip(LABELS, thresholds)),
        "gray_action": "abstain",
        "fallback": "none",
        "selection_split": "calibration_policy_half",
        "grid": {"step": .05, "includes_disable": True},
        "metrics": metrics,
        "gates": gates,
        "deployment_ready": False,
    }
