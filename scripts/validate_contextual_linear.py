"""Compare contextual character features and test evidence relocation across turns."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from context_pair_training import training_rows
from enterprise_router.runtime import LABELS
from validate_context_pair_training import FRESH_CASES, PAIR_WEIGHT, match_arms, measure
from validate_contextual_readout import paired_rows
from validate_lexical_routing import development_sets
from validate_text_baselines import terms


FEATURES = 4096
STEPS = 100
VIEW_NAMES = ("flat", "position", "user_evidence")


def fields(row, view):
    state = row["state"]
    if view == "flat":
        return [("flat", state)]
    components = row.get("projection_components", {"task": state[-1]["content"], "shared": ""})
    shared = components["shared"]
    local = [("task", [{"role": "user", "content": components["task"]}])]
    if view == "position":
        current = [("shared", [{"role": "user", "content": shared}])] if shared else []
        return [*local, *current, *(("history", [turn]) for turn in state[:-1])]
    evidence = [turn for turn in state[:-1] if turn["role"] == "user"]
    if shared:
        evidence.append({"role": "user", "content": shared})
    return [*local, *(("evidence", [turn]) for turn in evidence),
            *(("history", [turn]) for turn in state[:-1] if turn["role"] != "user")]


@lru_cache(maxsize=150_000)
def feature_index(channel, feature):
    key = hashlib.blake2b(f"{channel}:{feature}".encode(), digest_size=4).digest()
    return int.from_bytes(key, "big") % FEATURES


def vectors(rows, view):
    matrix = torch.zeros((len(rows), FEATURES))
    for index, row in enumerate(rows):
        counts = Counter()
        for channel, state in fields(row, view):
            for term, count in terms(state).items():
                counts[feature_index(channel, term)] += count
        columns, values = zip(*counts.items(), strict=True)
        matrix[index, list(columns)] = torch.tensor([math.log1p(value) for value in values])
    return matrix


def repeated_in_history(rows):
    """Keep identical task and gold, moving shared text into a previous user turn."""
    relocated = []
    for row in rows:
        if len(row["state"]) != 1:
            raise ValueError("Relocation expects an original single-turn diagnostic")
        components = row["projection_components"]
        task, context = components["task"], components["shared"]
        if not context or row["state"][0]["content"] != f"{context}\n{task}":
            raise ValueError("Could not reconstruct evidence relocation")
        relocated.append({**row, "id": row["id"] + ":history",
                          "state": [{"role": "user", "content": context},
                                    {"role": "user", "content": task}],
                          "projection_components": {"task": task, "shared": ""}})
    return relocated


def train_model(matrix, rows, pairs):
    labels = torch.tensor([LABELS.index(row["label"]) for row in rows])
    requests = Counter(row["request_id"] for row in rows)
    weights = torch.tensor([1 / (len(requests) * requests[row["request_id"]]) for row in rows])
    model = torch.nn.Linear(FEATURES, len(LABELS))
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.03, weight_decay=.01)
    if pairs:
        first, second = torch.tensor(pairs).T
        targets = F.one_hot(labels[second], num_classes=len(LABELS)) - F.one_hot(labels[first], num_classes=len(LABELS))
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = model(matrix)
        loss = weights @ F.cross_entropy(logits, labels, reduction="none")
        if pairs:
            loss = loss + PAIR_WEIGHT * (logits[second] - logits[first] - targets).square().mean()
        loss.backward()
        optimizer.step()
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Non-finite fitted character model")
    return model.eval()


def compare_predictions(rows, current, history):
    focus_indices = [index for index, row in enumerate(rows) if row["projected_subtask_id"] == "subtask-1"]
    return {"focus_rows": len(focus_indices),
            "invariant_focus_actions": sum(current[index] == history[index] for index in focus_indices)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, evaluation, metadata = development_sets(tokenizer, augment=False, include_components=True)
    base = corpora["mixed"]
    for name, cases in (("observed", None), ("fresh", FRESH_CASES)):
        panel = paired_rows(tokenizer) if cases is None else paired_rows(tokenizer, cases=cases)
        evaluation[f"{name}_pairs"] = panel
        evaluation[f"{name}_history_pairs"] = repeated_in_history(panel)
    paired = training_rows(tokenizer, explicit=False)
    explicit = training_rows(tokenizer, explicit=True)
    contrasts = match_arms(paired, explicit, base, evaluation)
    rows = [*base, *paired]
    report = {"scope": "CPU development-only character readouts and synthetic evidence relocation",
              "train_rows": len(rows), "train_context_pairs": len(contrasts), "feature_count": FEATURES,
              "steps": STEPS, "pair_weight": PAIR_WEIGHT, "dtype": "float32", "device": "cpu", **metadata,
              "train_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
              "results": {}}
    for view in VIEW_NAMES:
        matrix = vectors(rows, view)
        idf = torch.log((1 + len(rows)) / (1 + (matrix > 0).sum(dim=0))) + 1
        matrix = F.normalize(matrix * idf, dim=1)
        validation = {name: F.normalize(vectors(items, view) * idf, dim=1) for name, items in evaluation.items()}
        if view == "user_evidence" and any(not torch.equal(validation[f"{name}_pairs"], validation[f"{name}_history_pairs"])
                                           for name in ("observed", "fresh")):
            raise ValueError("The same user evidence produced different features after relocation")
        for pair_loss in (False, True):
            model = train_model(matrix, rows, contrasts if pair_loss else ())
            with torch.inference_mode():
                predictions = {name: [LABELS[index] for index in model(features).argmax(dim=1).tolist()]
                               for name, features in validation.items()}
            key = f"{view}_pair_loss" if pair_loss else view
            report["results"][key] = {"metrics": measure(evaluation, lambda name, _: predictions[name]),
                                      "relocation": {name: compare_predictions(evaluation[f"{name}_pairs"],
                                                     predictions[f"{name}_pairs"], predictions[f"{name}_history_pairs"])
                                                     for name in ("observed", "fresh")}}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
