"""Final frozen-test comparison of official baseline and supervised checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

from .runtime import (LABELS, apply_policy, check_partition_isolation, choose_skip_policy,
                      encode_rows, load_agent, load_questions, memory_stats,
                      probabilities, raw_logits, read_rows, synchronize)


def classification_metrics(truth, predicted):
    if not truth or len(truth) != len(predicted):
        raise ValueError("Nonempty equally sized truth/predicted required")
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    for actual, guess in zip(truth, predicted):
        matrix[LABELS.index(actual)][LABELS.index(guess)] += 1
    classes = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        actual = sum(matrix[i])
        guessed = sum(row[i] for row in matrix)
        precision = tp / guessed if guessed else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        classes[label] = {"precision": precision, "recall": recall, "f1": f1, "support": actual}
    return {"n": len(truth), "accuracy": sum(matrix[i][i] for i in range(3)) / len(truth),
            "macro_f1": sum(item["f1"] for item in classes.values()) / 3,
            "class_metrics": classes, "confusion_matrix": matrix,
            "confusion_order": list(LABELS), "confusion_rows": "actual", "confusion_columns": "predicted"}


def routing_metrics(truth, predictions):
    n = len(truth)
    skipped = [i for i, guess in enumerate(predictions) if guess == "skip"]
    correct = sum(truth[i] == "skip" for i in skipped)
    retrieve_total = sum(value == "retrieve" for value in truth)
    missed = sum(actual == "retrieve" and guess != "retrieve" for actual, guess in zip(truth, predictions))
    dangerous_skip = sum(actual == "retrieve" and guess == "skip" for actual, guess in zip(truth, predictions))
    excessive = sum(actual != "clarify" and guess == "clarify" for actual, guess in zip(truth, predictions))
    return {"auto_skip_count": len(skipped), "auto_skip_coverage": len(skipped) / n,
            "auto_skip_correct": correct, "auto_skip_precision": correct / len(skipped) if skipped else None,
            "missed_retrieval_count": missed,
            "missed_retrieval_rate": missed / retrieve_total if retrieve_total else None,
            "retrieve_misrouted_to_skip": dangerous_skip,
            "excessive_clarify_count": excessive, "excessive_clarify_rate": excessive / n}


def timing_summary(seconds, examples=None):
    ordered = sorted(seconds)
    if not ordered:
        return {}
    return {"calls": len(ordered), "total_seconds": sum(ordered),
            "mean_ms": statistics.mean(ordered) * 1000,
            "p50_ms": statistics.median(ordered) * 1000,
            "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] * 1000,
            "examples_per_second": (examples or len(ordered)) / sum(ordered)}


def evaluate_one(name, path, device, questions, partitions, args):
    from laya.common import temp_bucket
    agent = load_agent(path, device)
    temperature = agent.temperature_by_options.get(temp_bucket(0, 3), agent.temperature[0])
    policy_path = Path(path) / "policy.json"
    if name == "trained":
        if not policy_path.is_file():
            raise FileNotFoundError("Trained checkpoint requires calibration policy.json")
        policy = json.loads(policy_path.read_text())
    else:
        calibration_items = encode_rows(agent, questions, partitions["calibration"], args.max_len, args.head_max_len)
        calibration_logits, _ = raw_logits(agent, calibration_items, args.batch_size)
        policy = choose_skip_policy(probabilities(calibration_logits, temperature),
                                    [item["label"] for item in calibration_items])
    rows = partitions[args.split]
    items = encode_rows(agent, questions, rows, args.max_len, args.head_max_len)
    for _ in range(args.warmup):
        raw_logits(agent, items[:args.batch_size], args.batch_size)
        agent.system_one(rows[0]["state"], questions, max_len=args.max_len, head_max_len=args.head_max_len)
    logits, forward_seconds = raw_logits(agent, items, args.batch_size)
    raw_predicted = [LABELS[index] for index in logits.argmax(-1).tolist()]
    # A single-row forward removes batch-shape variation from the contract check.
    one_logits, _ = raw_logits(agent, items[:1], 1)
    expected = probabilities(one_logits, temperature)[0].tolist()
    check = agent.system_one(rows[0]["state"], questions, max_len=args.max_len, head_max_len=args.head_max_len)
    actual = [check["answers"]["rag_action"]["probabilities"][label] for label in LABELS]
    deviation = max(abs(a - b) for a, b in zip(expected, actual))
    if deviation > 0.001:
        raise AssertionError(f"{name}: raw/calibrated vs Agent probabilities differ: {deviation}")
    predicted, policy_predicted, end_to_end, details = [], [], [], []
    for i, row in enumerate(rows):
        synchronize(agent.device)
        began = time.perf_counter()
        answer = agent.system_one(row["state"], questions, max_len=args.max_len, head_max_len=args.head_max_len)["answers"]["rag_action"]
        probs = [answer["probabilities"][label] for label in LABELS]
        selected = apply_policy(probs, policy, answer["choice"])
        synchronize(agent.device)
        end_to_end.append(time.perf_counter() - began)
        predicted.append(answer["choice"])
        policy_predicted.append(selected)
        details.append({"id": row["id"], "domain": row["domain"], "actual": row["label"],
                        "forward_choice": raw_predicted[i], "agent_choice": answer["choice"],
                        "policy_choice": selected, "agent_probabilities": answer["probabilities"],
                        "state_truncated": items[i]["state_truncated"]})
    truth = [row["label"] for row in rows]
    per_domain = {}
    for domain in sorted({row["domain"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["domain"] == domain]
        per_domain[domain] = {"agent": classification_metrics([truth[i] for i in indices], [predicted[i] for i in indices]),
                              "policy": classification_metrics([truth[i] for i in indices], [policy_predicted[i] for i in indices])}
    result = {"checkpoint": str(Path(path).resolve()), "device": str(agent.device),
              "temperature": temperature, "policy": policy,
              "raw_forward": classification_metrics(truth, raw_predicted),
              "agent_calibrated": classification_metrics(truth, predicted),
              "deployment_policy": classification_metrics(truth, policy_predicted),
              "deployment_routing": routing_metrics(truth, policy_predicted), "per_domain": per_domain,
              "probability_contract_max_error": deviation,
              "truncated_rows": sum(item["state_truncated"] for item in items),
              "forward_timing": {"scope": "batch model.forward only; encoding/collation excluded",
                                 "batch_size": args.batch_size, **timing_summary(forward_seconds, len(rows))},
              "deployment_timing": {"scope": "single request Agent tokenization/forward/decode/policy; checkpoint load excluded",
                                    **timing_summary(end_to_end)},
              "warmup_calls_excluded": args.warmup, "memory_after_evaluation": memory_stats(agent.device),
              "predictions": details}
    del agent
    gc.collect()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--trained-model", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--schema", default="schema.json")
    parser.add_argument("--output", default="reports/evaluation.json")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--head-max-len", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--split", choices=("test", "challenge"), default="test",
                        help="Frozen evaluation only; never used for calibration/tuning")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.warmup < 1:
        parser.error("batch-size and warmup must be positive")
    cfg = json.loads((Path(args.trained_model) / "rl_agent_config.json").read_text())
    args.max_len = args.max_len or cfg["max_len"]
    args.head_max_len = args.head_max_len or cfg["head_max_len"]
    questions = load_questions(args.schema)
    trained_questions = load_questions(Path(args.trained_model) / "schema.json")
    if questions != trained_questions:
        raise ValueError("Evaluation schema must exactly match the trained checkpoint")
    partitions = {split: read_rows(Path(args.data_dir) / f"{split}.jsonl", split)
                  for split in ("train", "validation", "calibration", args.split)}
    check_partition_isolation(partitions)
    report = {"scope": "synthetic local held-out evaluation; not production acceptance",
              "labels": list(LABELS), "evaluation_split": args.split, "evaluation_ids": [row["id"] for row in partitions[args.split]],
              "max_len": args.max_len, "head_max_len": args.head_max_len,
              "inference_precision": "fp32", "baseline": evaluate_one("baseline", args.base_model, args.device, questions, partitions, args),
              "trained": evaluate_one("trained", args.trained_model, args.device, questions, partitions, args)}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(path), "baseline_macro_f1": report["baseline"]["agent_calibrated"]["macro_f1"],
                      "trained_macro_f1": report["trained"]["agent_calibrated"]["macro_f1"]}))


if __name__ == "__main__":
    main()
