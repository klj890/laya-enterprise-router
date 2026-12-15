"""Fixed three-seed majority voting and arithmetic probability ensembling."""
from __future__ import annotations

from collections import Counter
import math

LABELS = ("retrieve", "skip", "clarify")


def majority_actions(predictions, labels=LABELS):
    if not predictions:
        raise ValueError("Ensemble predictions must be nonempty")
    actions = []
    for votes in predictions:
        if len(votes) != 3:
            raise ValueError("Every request requires exactly three seed votes")
        if any(vote not in labels for vote in votes):
            raise ValueError("Unknown seed action")
        counts = Counter(votes)
        actions.append(next(label for label in labels if counts[label] == max(counts.values())))
    return actions


def mean_probabilities(probability_rows):
    if not probability_rows:
        raise ValueError("Probability ensemble must be nonempty")
    result = []
    for models in probability_rows:
        if len(models) != 3:
            raise ValueError("Every request requires exactly three probability rows")
        if any(len(probabilities) != len(LABELS) for probabilities in models):
            raise ValueError("Every probability row must contain three actions")
        values = [float(value) for probabilities in models for value in probabilities]
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError("Probabilities must be finite and nonnegative")
        for probabilities in models:
            if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6):
                raise ValueError("Probabilities must sum to one")
        result.append([sum(probabilities[index] for probabilities in models) / 3 for index in range(len(LABELS))])
    return result


def seed_accuracy(predictions, gold):
    if not predictions or len(predictions) != 3 or not gold:
        raise ValueError("Accuracy comparison requires three seeds and gold labels")
    if any(len(seed) != len(gold) for seed in predictions):
        raise ValueError("Seed predictions and gold labels must have equal lengths")
    per_seed = [sum(action == label for action, label in zip(seed, gold)) / len(gold)
                for seed in predictions]
    return {
        "per_seed": per_seed,
        "mean_accuracy": sum(per_seed) / len(per_seed),
        "best_accuracy": max(per_seed),
    }
