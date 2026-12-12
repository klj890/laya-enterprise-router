"""Compare single-pass lexical routings on development splits and a separate diagnostic."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from enterprise_router.protocol import final_action_metrics, gate_results
from enterprise_router.train import candidate_partitions
from long_training_coverage import content_sha256, development_rows
from project_long_training import project
from validate_long_direct_panel import panel
from validate_text_baselines import fit_naive_bayes


def score(rows, classify, *, group_by_request):
    return score_predictions(rows, (classify(row["state"]) for row in rows), group_by_request=group_by_request)


def score_predictions(rows, actions, *, group_by_request):
    predicted = [
        {"id": row["id"], "request_id": row["request_id"], "gold_action": row["label"],
         "final_action": action, "execution": row["expected_execution"]}
        for row, action in zip(rows, actions, strict=True)
    ]
    metrics = final_action_metrics(predicted)
    report = {"actions": metrics, "gates": gate_results(metrics, POLICY_THRESHOLDS), "predictions": predicted}
    correct = Counter()
    totals = Counter()
    for item in predicted:
        kind = item["execution"]
        totals[kind] += 1
        correct[kind] += item["gold_action"] == item["final_action"]
    report["by_execution"] = {
        kind: {"correct": correct[kind], "total": total} for kind, total in sorted(totals.items())
    }
    if group_by_request:
        grouped = defaultdict(list)
        for item in predicted:
            grouped[item["request_id"]].append(item["gold_action"] == item["final_action"])
        by_size = defaultdict(list)
        for outcomes in grouped.values():
            by_size[len(outcomes)].append(all(outcomes))
        report["request_completion"] = {
            str(count): {"correct": sum(values), "total": len(values), "passed": sum(values) / len(values) >= .80}
            for count, values in sorted(by_size.items())
        }
    return report


def pair(path):
    raw = path.read_bytes()
    return list(map(json.loads, raw.splitlines())), hashlib.sha256(raw).hexdigest()


def development_sets(tokenizer, *, augment, include_components=False):
    short = candidate_partitions(Path("data-v3"))
    _, short_train_sha = pair(Path("data-v3/train.jsonl"))
    _, short_validation_sha = pair(Path("data-v3/validation.jsonl"))
    long_train, long_train_sha = pair(Path("data-v3-long/train.jsonl"))
    long_validation, long_validation_sha = pair(Path("data-v3-long/validation.jsonl"))
    projected_train = [item for row in long_train
                       for item in project(row, "train", tokenizer, include_components=include_components)]
    projected_validation = [item for row in long_validation
                            for item in project(row, "validation", tokenizer, include_components=include_components)]
    supplemental = []
    for row in panel(tokenizer):
        identity = row["id"]
        metadata = {"request_id": identity, "group_id": identity, "conversation_id": identity,
                    "domain": "supplemental", "split": "validation"}
        supplemental.extend(project({**row, **metadata}, "validation", tokenizer,
                                    include_components=include_components))
    corpora = {"short": short["train"], "mixed": [*short["train"], *projected_train]}
    augmentation = list(development_rows()) if augment else []
    if augmentation:
        overlap = {normalized_state(row["state"]) for row in augmentation} & {
            normalized_state(row["state"]) for row in [*short["validation"], *projected_validation, *supplemental]
        }
        if overlap:
            raise ValueError("Augmentation overlaps the normalized complete validation inputs")
        corpora = {"mixed_augmented": [*corpora["mixed"], *augmentation]}
    metadata = {
        "inputs": {"short_train": short_train_sha, "short_validation": short_validation_sha,
                   "long_train": long_train_sha, "long_validation": long_validation_sha},
    }
    if augmentation:
        metadata["augmentation"] = {"sha256": content_sha256(augmentation), "rows": len(augmentation),
                                    "families": len({row["group_id"] for row in augmentation}),
                                    "execution_counts": Counter(row["expected_execution"] for row in augmentation)}
    return corpora, {"short": short["validation"], "long": projected_validation,
                     "supplemental_direct": supplemental}, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--augment", action="store_true", help="Measure the additional train-only phrasing corpus")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, evaluation, metadata = development_sets(tokenizer, augment=args.augment)
    report = {"scope": "train-only fitting; fixed validation and authored direct-handling diagnostic",
              "device": "cpu", "one_classifier_per_request_or_task": True,
              "inputs": metadata["inputs"], "results": {}}
    if "augmentation" in metadata:
        report["augmentation"] = metadata["augmentation"]
    for name, rows in corpora.items():
        for binary in (False, True):
            model = fit_naive_bayes(rows, binary=binary)
            label = name + ("_binary" if binary else "_counts")
            report["results"][label] = {
                "train_rows": len(rows),
                **{split: score(eval_rows, model, group_by_request=split != "short")
                   for split, eval_rows in evaluation.items()},
            }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
