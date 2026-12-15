"""Development-only probability calibration and cross-fitted risk analysis."""
from __future__ import annotations

from collections import defaultdict
import hashlib

from .policy_v3 import POLICY_THRESHOLDS, apply_confidence_policy, choose_confidence_policy
from .protocol import final_action_metrics, gate_results
from .runtime import LABELS, fit_temperature, probabilities


def probability_metrics(probability_rows, labels):
    import torch

    probs = torch.as_tensor(probability_rows, dtype=torch.float64)
    gold = torch.as_tensor(labels, dtype=torch.long)
    if probs.ndim != 2 or probs.shape[1] != len(LABELS) or len(probs) != len(gold) or not len(gold):
        raise ValueError("Expected nonempty N x 3 probabilities with matching labels")
    if not torch.isfinite(probs).all() or (probs < 0).any() or not torch.allclose(
            probs.sum(dim=1), torch.ones(len(probs), dtype=probs.dtype), atol=1e-6):
        raise ValueError("Probabilities must be finite, nonnegative and sum to one")
    if (gold < 0).any() or (gold >= len(LABELS)).any():
        raise ValueError("Unknown label index")

    confidence, choices = probs.max(dim=1)
    correct = choices == gold
    one_hot = torch.nn.functional.one_hot(gold, num_classes=len(LABELS))
    labeled = probs[torch.arange(len(gold)), gold]
    bins = (confidence * 10).long().clamp(max=9)
    rows = []
    ece = 0.0
    for index in range(10):
        selected = bins == index
        count = int(selected.sum())
        if count:
            accuracy = float(correct[selected].float().mean())
            mean_confidence = float(confidence[selected].mean())
            ece += count / len(gold) * abs(accuracy - mean_confidence)
            rows.append({"bin_index": index, "count": count, "mean_confidence": mean_confidence,
                         "correct": int(correct[selected].sum())})
    risk = []
    for threshold in (0, .5, .7, .8, .9, .95, .99):
        covered = confidence >= threshold
        accepted = int(covered.sum())
        errors = int((covered & ~correct).sum())
        risk.append({"threshold": threshold, "accepted": accepted, "total": len(gold),
                     "wrong": errors, "selective_risk": errors / accepted if accepted else None})
    return {
        "nll": float(-labeled.clamp_min(torch.finfo(probs.dtype).tiny).log().mean()),
        "multiclass_brier": float((probs - one_hot).square().sum(dim=1).mean()),
        "top_label_ece": ece,
        "reliability_nonempty_bins": rows,
        "fixed_threshold_coverage_and_risk": risk,
    }


def fold_roles(rows, folds=4):
    if folds < 3:
        raise ValueError("Cross-fitted calibration requires at least three folds")
    domains = defaultdict(set)
    for row in rows:
        domains[row["domain"]].add(row["scenario_family_id"])
    fold_by_family = {}
    for families in domains.values():
        ordered = sorted(families, key=lambda family: hashlib.sha256(
            f"thesis-v4-calibration:{family}".encode()).digest())
        fold_by_family.update((family, index % folds) for index, family in enumerate(ordered))
    roles = []
    for scoring_fold in range(folds):
        policy_fold = (scoring_fold + 1) % folds
        temperature_families = {family for family, fold in fold_by_family.items()
                                if fold not in (scoring_fold, policy_fold)}
        policy_families = {family for family, fold in fold_by_family.items() if fold == policy_fold}
        scoring_families = {family for family, fold in fold_by_family.items() if fold == scoring_fold}
        scoring_labels = {row["gold_action"] for row in rows
                          if row["scenario_family_id"] in scoring_families}
        if set(scoring_labels) != set(LABELS):
            raise ValueError("Every scoring fold needs all three actions")
        roles.append({
            "scoring_fold": scoring_fold,
            "policy_fold": policy_fold,
            "temperature_families": sorted(temperature_families),
            "policy_families": sorted(policy_families),
            "scoring_families": sorted(scoring_families),
            "scoring_labels": sorted(scoring_labels),
        })
    return roles


def _routing(gold, actions):
    outcomes = [{"gold_action": LABELS[label], "final_action": action,
                 "fallback_used": False, "unfinished": action == "abstain"}
                for label, action in zip(gold, actions, strict=True)]
    return {
        "correct": sum(row["gold_action"] == row["final_action"] for row in outcomes),
        "abstained": actions.count("abstain"),
        "metrics": final_action_metrics(outcomes),
        "gate_results": gate_results(final_action_metrics(outcomes), POLICY_THRESHOLDS),
    }


def cross_fitted_calibration(logits, rows):
    import torch

    gold = torch.tensor([LABELS.index(row["gold_action"]) for row in rows])
    if logits.shape != (len(rows), len(LABELS)) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite N x 3 logits matching calibration rows")
    raw = probabilities(logits, 1.0)
    raw_choices = [LABELS[index] for index in logits.argmax(dim=1).tolist()]
    score_probs = torch.empty_like(raw)
    raw_policy_actions = [None] * len(rows)
    scaled_policy_actions = [None] * len(rows)
    fold_details = []
    for role in fold_roles(rows):
        temperature_indices = [index for index, row in enumerate(rows)
                               if row["scenario_family_id"] in role["temperature_families"]]
        policy_indices = [index for index, row in enumerate(rows)
                          if row["scenario_family_id"] in role["policy_families"]]
        scoring_indices = [index for index, row in enumerate(rows)
                           if row["scenario_family_id"] in role["scoring_families"]]
        temperature, _ = fit_temperature(logits[temperature_indices], gold[temperature_indices])
        scaled = probabilities(logits, temperature)
        score_probs[scoring_indices] = scaled[scoring_indices]
        details = {**role, "temperature": temperature}
        for name, probs, selected in (("raw", raw, raw_policy_actions),
                                      ("scaled", scaled, scaled_policy_actions)):
            policy = choose_confidence_policy(probs[policy_indices].tolist(), gold[policy_indices].tolist())
            details[name] = {"fit_gate_status": policy["status"], "thresholds": policy["action_thresholds"]}
            for index in scoring_indices:
                selected[index] = apply_confidence_policy(
                    [round(value, 4) for value in probs[index].tolist()], policy, raw_choices[index])
        fold_details.append(details)
    if any(action is None for actions in (raw_policy_actions, scaled_policy_actions) for action in actions):
        raise ValueError("Missing out-of-fold policy action")
    if (score_probs.argmax(dim=1) != logits.argmax(dim=1)).any():
        raise ValueError("Positive temperature scaling changed raw argmax")
    return {
        "status": "development_only",
        "final_deployment_policy": False,
        "test_used": False,
        "rows": len(rows),
        "folds": fold_details,
        "raw_probabilities": probability_metrics(raw, gold),
        "cross_fitted_temperature": probability_metrics(score_probs, gold),
        "raw_actions": _routing(gold.tolist(), raw_choices),
        "cross_fitted_raw_thresholds": _routing(gold.tolist(), raw_policy_actions),
        "cross_fitted_scaled_thresholds": _routing(gold.tolist(), scaled_policy_actions),
    }
