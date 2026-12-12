"""Detect synthetic action patterns using train data and observable layout alone."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

from enterprise_router.runtime import LABELS
from validate_lexical_routing import development_sets, pair, score_predictions
from validate_text_baselines import fit_naive_bayes


TENANT = re.compile(r"背景材料指定共享租户为tenant-(\d+)(?=。)")
TENANT_SHIFT = 3


def visible_id(row):
    found = TENANT.search(row["state"][-1]["content"])
    if found is None:
        raise ValueError("Expected a synthetic tenant identifier in visible context")
    return int(found[1])


def fit_periodic(rows):
    data = [(visible_id(row), [task["gold_action"] for task in row["subtasks"][:2]]) for row in rows]
    if len({ident for ident, _ in data}) != len(data):
        raise ValueError("Duplicate synthetic tenant identifiers in train")
    for period in range(1, len(data) // 2 + 1):
        labels = {}
        repetitions = Counter()
        for ident, actions in data:
            key = ident % period
            repetitions[key] += 1
            if labels.setdefault(key, actions) != actions:
                break
        else:
            if len(labels) == period and min(repetitions.values()) >= 2:
                return period, labels
    raise ValueError("No fully repeated period learned on train")


def fit_transitions(rows):
    transitions = {}
    for row in rows:
        labels = [task["gold_action"] for task in row["subtasks"]]
        for index, label in enumerate(labels[2:]):
            key = tuple(labels[index:index + 2])
            if transitions.setdefault(key, label) != label:
                raise ValueError("Training action sequence depends on more than the two prior actions")
    return transitions


def shifted_states(rows, *, erase):
    changed = []
    for row in rows:
        last = row["state"][-1]
        text, count = TENANT.subn(
            (lambda _: "背景材料指定共享租户为演练租户甲") if erase else
            (lambda match: f"背景材料指定共享租户为tenant-{int(match[1]) + TENANT_SHIFT:03d}"),
            last["content"],
        )
        if count != 1:
            raise ValueError("Expected one tenant in the projected long row")
        changed.append({**row, "state": [*row["state"][:-1], {**last, "content": text}]})
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train, train_sha = pair(Path("data-v3-long/train.jsonl"))
    validation, validation_sha = pair(Path("data-v3-long/validation.jsonl"))
    if any(row["split"] != "train" for row in train) or any(row["split"] != "validation" for row in validation):
        raise ValueError("Only original train and validation are allowed in this diagnostic")
    period, labels = fit_periodic(train)
    transitions = fit_transitions(train)
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, evaluation, metadata = development_sets(tokenizer, augment=True)
    projected = evaluation["long"]
    prediction = {}
    for shift in (0, TENANT_SHIFT):
        actions = {}
        for row in validation:
            sequence = labels[(visible_id(row) + shift) % period].copy()
            while len(sequence) < len(row["subtasks"]):
                sequence.append(transitions[tuple(sequence[-2:])])
            for task, label in zip(row["subtasks"], sequence, strict=True):
                actions[f"{row['id']}:{task['subtask_id']}"] = label
        prediction[shift] = [actions[row["id"]] for row in projected]
    lexical = fit_naive_bayes(corpora["mixed_augmented"])
    inputs = {"original": projected, "tenant_shifted": shifted_states(projected, erase=False),
              "tenant_neutralized": shifted_states(projected, erase=True)}
    scores = {}
    for name, guesses in (("tenant_periodic_original", prediction[0]), ("tenant_periodic_shifted", prediction[TENANT_SHIFT]),
                          *((f"lexical_{name}", [lexical(row["state"]) for row in rows]) for name, rows in inputs.items())):
        result = score_predictions(projected, guesses, group_by_request=True)
        del result["predictions"]
        scores[name] = result
    report = {"scope": "synthetic generator leakage diagnostic; no user data, calibration, or blind split",
              "periodic_rule": {"train_inferred_period": period, "complete_training_cycles": len(train) // period,
                                "tenant_shift": TENANT_SHIFT,
                                "observed_two_action_transitions": len(transitions),
                                "input": "visible tenant suffix and subtask position; no task wording",
                                "allowed_actions": list(LABELS)},
              "train_sha256": train_sha, "validation_sha256": validation_sha, "lexical_inputs": metadata,
              "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "results": scores}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
