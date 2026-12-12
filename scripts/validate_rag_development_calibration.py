"""Replay temperature and policy fitting in disjoint synthetic development folds."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from audit_routing_development_gates import reference_rows
from enterprise_router.policy_v3 import POLICY_THRESHOLDS, apply_confidence_policy, choose_confidence_policy
from enterprise_router.protocol import final_action_metrics, gate_results
from enterprise_router.runtime import (LABELS, apply_policy, checkpoint_artifact_hashes, encode_rows, fit_temperature,
                                       load_agent, load_deployment_policy, load_questions, probabilities, raw_logits)


FOLDS = 4
RISK_THRESHOLDS = (0, .5, .7, .8, .9, .95, .99)
ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DATA_SHA = "7bd6d7fc16d1739474350ba4ff25ec9677179611e1fadb2c2f1fa50ae42f1abb"


def assign(rows):
    domains = defaultdict(set)
    identities = defaultdict(set)
    for row in rows:
        family = row["scenario_family_id"]
        domains[row["domain"]].add(family)
        identities["family", family].add(row["domain"])
        for key in ("group_id", "conversation_id"):
            if row[key]:
                identities[key, row[key]].add(family)
    if any(len(group) != 1 for group in identities.values()):
        raise ValueError("A related group crosses the scenario-family grouping key")
    fold_by_family = {}
    for families in domains.values():
        ordered = sorted(families, key=lambda family: sha256(f"calibration-dev-v1:{family}".encode()).digest())
        fold_by_family.update((family, index % FOLDS) for index, family in enumerate(ordered))
    return [fold_by_family[row["scenario_family_id"]] for row in rows]


def reliability(probs, gold):
    confidence, choices = probs.max(dim=1)
    correct = choices == gold
    one_hot = torch.nn.functional.one_hot(gold, num_classes=len(LABELS))
    labeled = probs[torch.arange(len(gold)), gold]
    bins = (confidence * 10).long().clamp(max=9)
    rows = []
    ece = 0.0
    for index in range(10):
        select = bins == index
        count = int(select.sum())
        if count:
            accuracy = float(correct[select].float().mean())
            mean_confidence = float(confidence[select].mean())
            ece += count / len(gold) * abs(accuracy - mean_confidence)
            rows.append({"bin_index": index, "count": count, "mean_confidence": mean_confidence,
                         "correct": int(correct[select].sum())})
    risk = []
    for threshold in RISK_THRESHOLDS:
        covered = confidence >= threshold
        accepted = int(covered.sum())
        errors = int((covered & ~correct).sum())
        risk.append({"threshold": threshold, "accepted": accepted, "total": len(gold), "wrong": errors,
                     "selective_risk": errors / accepted if accepted else None})
    return {"nll": float(-labeled.clamp_min(torch.finfo(probs.dtype).tiny).log().mean()),
            "multiclass_brier": float((probs - one_hot).square().sum(dim=1).mean()), "top_label_ece": ece,
            "reliability_nonempty_bins": rows, "fixed_threshold_coverage_and_risk": risk}


def routing(gold, actions):
    outcomes = [{"gold_action": LABELS[label], "final_action": action, "unfinished": action == "abstain"}
                for label, action in zip(gold.tolist(), actions, strict=True)]
    metrics = final_action_metrics(outcomes)
    return {"correct": sum(row["gold_action"] == row["final_action"] for row in outcomes),
            "abstained": actions.count("abstain"), "metrics": metrics,
            "gate_results": gate_results(metrics, POLICY_THRESHOLDS)}


def evaluate(rows, logits, existing):
    gold = torch.tensor([LABELS.index(row["label"]) for row in rows])
    raw_choices = [LABELS[value] for value in logits.argmax(dim=1).tolist()]
    raw = probabilities(logits, 1.0)
    folds = assign(rows)
    temperatures, score_probs = [], torch.empty_like(raw)
    raw_policy_actions = [None] * len(rows)
    scaled_policy_actions = [None] * len(rows)
    for fold in range(FOLDS):
        policy_fold = (fold + 1) % FOLDS
        fit = [index for index, group in enumerate(folds) if group not in (fold, policy_fold)]
        policy_rows = [index for index, group in enumerate(folds) if group == policy_fold]
        scoring = [index for index, group in enumerate(folds) if group == fold]
        if any(set(gold[indexes].tolist()) != set(range(len(LABELS))) for indexes in (fit, policy_rows, scoring)):
            raise ValueError("Each development role needs all three reference actions")
        temperature, _ = fit_temperature(logits[fit], gold[fit])
        scaled = probabilities(logits, temperature)
        score_probs[scoring] = scaled[scoring]
        details = {"scoring_fold": fold, "temperature": temperature, "temperature_rows": len(fit),
                   "policy_rows": len(policy_rows), "scored_rows": len(scoring)}
        for name, probs, selected in (("raw", raw, raw_policy_actions), ("scaled", scaled, scaled_policy_actions)):
            policy = choose_confidence_policy(probs[policy_rows].tolist(), gold[policy_rows].tolist())
            details[name] = {"fit_gate_status": policy["status"], "thresholds": policy["action_thresholds"]}
            for index in scoring:
                rounded = [round(value, 4) for value in probs[index].tolist()]
                selected[index] = apply_confidence_policy(rounded, policy, raw_choices[index])
        temperatures.append(details)
    if any(action is None for actions in (raw_policy_actions, scaled_policy_actions) for action in actions):
        raise ValueError("Missing out-of-fold policy decision")
    if (score_probs.argmax(dim=1) != logits.argmax(dim=1)).any():
        raise ValueError("Positive temperature scaling changed the raw argmax")
    embedded = probabilities(logits, existing["temperature"])
    legacy = [apply_policy([round(value, 4) for value in probs], existing["policy"], choice)
              for probs, choice in zip(embedded.tolist(), raw_choices, strict=True)]
    return {"folds": temperatures, "raw": {"reliability": reliability(raw, gold), "routing": routing(gold, raw_choices)},
            "cross_fitted_temperature": reliability(score_probs, gold), "legacy": routing(gold, legacy),
            "cross_fitted_raw_thresholds": routing(gold, raw_policy_actions),
            "cross_fitted_scaled_thresholds": routing(gold, scaled_policy_actions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=ROOT / "checkpoints/run-3", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    rows = reference_rows(ROOT / "data-v3/validation.jsonl", EXPECTED_DATA_SHA)
    artifacts = checkpoint_artifact_hashes(args.model)
    if not artifacts:
        raise ValueError("The checkpoint needs weights and all local tokenizer and encoder sidecars")
    questions = load_questions(args.model / "schema.json")
    legacy_policy = load_deployment_policy(args.model / "policy.json")
    started = perf_counter()
    agent = load_agent(args.model, args.device)
    cold = perf_counter() - started
    encoded = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
    if any(row["state_truncated"] for row in encoded):
        raise ValueError("The development calibration panel requires complete context")
    _, first = raw_logits(agent, encoded[:4], 4)
    logits, warm = raw_logits(agent, encoded, 4)
    if checkpoint_artifact_hashes(args.model) != artifacts:
        raise ValueError("Checkpoint changed during development evaluation")
    report = {"scope": "validation-only grouped diagnostic; previously observed synthetic development data; no deployment policy",
              "device": str(agent.device), "precision": "fp32", "fit_device": "cpu", "rows": len(rows),
              "input_sha256": EXPECTED_DATA_SHA, "checkpoint_artifacts_sha256": artifacts,
              "cold_load_seconds": cold, "first_forward_seconds": sum(first), "warm_forward_seconds": sum(warm),
              "scores": evaluate(rows, logits, {"temperature": agent.temperature[0], "policy": legacy_policy})}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
