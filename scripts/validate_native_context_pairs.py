"""Replay the authored context contrasts through native Laya logits."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path

import torch

from enterprise_router.long_route import classify_states
from enterprise_router.runtime import load_agent, load_questions
from validate_contextual_readout import PAIR_CASES, pair_metrics, paired_rows


def replay(model, device, cases=PAIR_CASES, *, compare_history=False):
    agent = load_agent(model, device)
    questions = load_questions(model / "schema.json")
    rows = paired_rows(agent.tok, cases=cases)
    requests = defaultdict(list)
    for row in rows:
        requests[row["request_id"]].append(row)
    relocated_requests = defaultdict(list)
    if compare_history:
        from validate_contextual_linear import repeated_in_history
        for row in repeated_in_history(rows):
            relocated_requests[row["request_id"]].append(row)
    scores = {}
    predictions = {}
    views = {"joint": requests, "task_only": requests}
    if compare_history:
        views["joint_history"] = relocated_requests
    for view, inputs in views.items():
        actions = []
        for tasks in inputs.values():
            states = [row["state"] for row in tasks]
            if view == "task_only":
                states = [[*state[:-1], {"role": "user", "content": row["projection_components"]["task"]}]
                          for row, state in zip(tasks, states, strict=True)]
            decisions, timing = classify_states(agent, questions, states, None, 2)
            if len(decisions) != len(tasks) or timing["truncated_rows"]:
                raise ValueError("Truncated or missing native context decision")
            actions.extend(row["action"] for row in decisions)
        predictions[view] = actions
        action_metrics = pair_metrics(rows, actions)
        if view == "task_only" and action_metrics["action_changed"]:
            raise ValueError("Repeated task-only inputs produced different labels")
        scores[view] = {
            **action_metrics,
            "all_task_actions_correct": sum(row["label"] == decision for row, decision in zip(rows, actions, strict=True)),
            "all_task_actions_total": len(rows),
        }
    with (model / "model.safetensors").open("rb") as weights:
        identity = hashlib.file_digest(weights, "sha256").hexdigest()
    result = {"checkpoint": model.name, "sha256": identity, "results": scores}
    if compare_history:
        from validate_contextual_linear import compare_predictions
        result["relocation"] = compare_predictions(rows, predictions["joint"], predictions["joint_history"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--device", default="cpu", choices=("mps", "cpu"))
    parser.add_argument("--panel", default="original", choices=("original", "fresh"))
    parser.add_argument("--compare-history", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    runs = []
    cases = PAIR_CASES
    if args.panel == "fresh":
        from validate_context_pair_training import FRESH_CASES
        cases = FRESH_CASES
    for model in args.models:
        runs.append(replay(model, args.device, cases, compare_history=args.compare_history))
        gc.collect()
    report = {"scope": "raw logits, fixed authored development pairs, no external calls",
              "context_pairs_sha256": hashlib.sha256(json.dumps(cases, ensure_ascii=False).encode()).hexdigest(),
              "device": args.device, "precision": "fp32", "within_request_batch_size": 2,
              "torch_intraop_threads": torch.get_num_threads(), "runs": runs}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
