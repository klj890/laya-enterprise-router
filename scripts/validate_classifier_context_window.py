"""Replay wider classifier windows without changing weights, schema, or policy."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from enterprise_router.long_route import classify_states
from enterprise_router.runtime import LABELS, encode_rows, load_agent, load_deployment_policy, load_questions, memory_stats
from validate_bounded_history_projection import new_cases, previous_cases
from validate_crossed_evidence_relevance import digest
from validate_integrated_long_route import sha, turn


WINDOWS = (256, 384, 512)
BATCH = 4


@contextmanager
def window(agent, limit):
    original = agent.cfg["max_len"]
    agent.cfg["max_len"] = limit
    try:
        yield
    finally:
        agent.cfg["max_len"] = original


def project(case, method):
    return [
        [*(turn(text) for index, text in enumerate(case.history) if method == "full_history" or index in task.reference),
         turn(task.text)]
        for task in case.tasks
    ]


def sequence_signature(rows):
    return digest([(row["ids"], row["markers"], row["qtype"], row["options"]) for row in rows])


def p95(values):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[(95 * len(ordered) + 99) // 100 - 1], 2)


def measure(counts, case, actions, items, forward):
    counts["requests"] += 1
    counts["tasks"] += len(case.tasks)
    counts["requests_with_complete_actions"] += bool(actions)
    counts["uncovered_encoded_rows"] += sum(item["state_truncated"] for item in items)
    counts["requested_state_tokens"] += sum(item["state_tokens"] for item in items)
    counts["forward_batches"] += forward["forward_batches"]
    counts["padded_forward_tokens"] += forward["padded_tokens"]
    for label in LABELS:
        counts[f"{label}_reference"] += sum(task.label == label for task in case.tasks)
    for name, column in (("raw", "model_choice"), ("policy", "action")):
        outputs = [action[column] for action in actions]
        for gold, observed in zip(case.tasks, outputs):
            counts[f"{name}_{gold.label}_correct"] += gold.label == observed
        counts[f"{name}_complete_requests"] += outputs == [task.label for task in case.tasks]
        counts[f"{name}_focus_correct"] += bool(outputs) and outputs[0] == case.tasks[0].label
    counts["reference_nonrag_tasks"] += sum(task.label != "retrieve" for task in case.tasks)
    counts["policy_nonrag_retrieve"] += sum(
        task.label != "retrieve" and action["action"] == "retrieve" for task, action in zip(case.tasks, actions)
    )


def evaluate(agent, questions, policy, cases, method, limit, baseline):
    by_size, by_variant = defaultdict(Counter), defaultdict(Counter)
    accepted_latencies = defaultdict(list)
    accepted_forward = defaultdict(list)
    compatibility = Counter()
    needed_lengths = []
    focus_cases = []
    prepared = [project(case, method) for case in cases]
    with window(agent, limit):
        for index, (case, states) in enumerate(zip(cases, prepared, strict=True)):
            items = encode_rows(agent, questions, [{"state": state, "label": "skip"} for state in states],
                                limit, agent.cfg["head_max_len"])
            signatures = sequence_signature(items)
            needed_lengths.append(max(len(row["ids"]) + row["state_tokens"] - row["state_tokens_kept"] for row in items))
            start = perf_counter()
            actions, timing = classify_states(agent, questions, states, policy, BATCH)
            elapsed = (perf_counter() - start) * 1000
            if any(row["state_truncated"] for row in items):
                if actions or timing["forward_batches"]:
                    raise ValueError("The coverage guard allowed a truncated sequence")
            elif len(actions) != len(case.tasks):
                raise ValueError("Fully covered input did not return every decision")
            size = str(len(case.tasks))
            for bucket in (by_size[size], by_variant[case.variant]):
                measure(bucket, case, actions, items, timing)
            if actions:
                accepted_latencies[size].append(elapsed)
                accepted_forward[size].append(timing["forward_ms"])
            focus_cases.append(actions[0]["model_choice"] if actions else None)
            if limit == WINDOWS[0]:
                baseline.append((signatures, actions))
            else:
                original_tokens, original_actions = baseline[index]
                if original_actions:
                    compatibility["covered_at_default"] += 1
                    compatibility["unchanged_token_sequence"] += original_tokens == signatures
                    compatibility["unchanged_decisions_including_probabilities"] += original_actions == actions
                elif actions:
                    compatibility["newly_covered"] += 1
                    compatibility["newly_covered_raw_whole_request_correct"] += (
                        [row["model_choice"] for row in actions] == [task.label for task in case.tasks]
                    )
    timings = {size: {"successful_calls": len(accepted_latencies[size]),
                      "warm_classifier_p95_ms": p95(accepted_latencies[size]),
                      "warm_forward_p95_ms": p95(accepted_forward[size])} for size in by_size}
    return {"by_task_count": by_size, "by_variant": by_variant, "compatibility": compatibility,
            "median_needed_sequence_tokens": sorted(needed_lengths)[len(needed_lengths) // 2],
            "maximum_needed_sequence_tokens": max(needed_lengths), "timing": timings}, focus_cases


def paired_focus(cases, predictions):
    by_pair = defaultdict(dict)
    for case, prediction in zip(cases, predictions, strict=True):
        kind, state = case.variant.split(":")
        by_pair[(case.family, len(case.tasks), kind)][state] = prediction
    counts = Counter()
    for pair in by_pair.values():
        if pair.keys() != {"provided", "missing"}:
            raise ValueError("Evidence-switch pair is incomplete")
        counts["pairs"] += 1
        paired = pair["provided"] is not None and pair["missing"] is not None
        counts["both_covered"] += paired
        counts["raw_actions_both_correct"] += pair["provided"] == "skip" and pair["missing"] == "retrieve"
        counts["raw_actions_same_when_both_covered"] += paired and pair["provided"] == pair["missing"]
    return counts


def verify_oversized_request(agent, questions, policy):
    state = [turn("已撤销的旧演示事项只保留备份，不用于本轮对象确认。") for _ in range(36)]
    state.append(turn("把原句「样本已归档」改成标题"))
    outcomes = {}
    for limit in WINDOWS:
        with window(agent, limit):
            actions, timing = classify_states(agent, questions, [state], policy, BATCH)
        if actions or timing["truncated_rows"] != 1 or timing["forward_batches"]:
            raise ValueError("An oversized request did not fail before model forward")
        outcomes[str(limit)] = {"truncated_rows": timing["truncated_rows"], "forward_batches": timing["forward_batches"]}
    return outcomes


def batch_comparison(agent, questions, policy, cases):
    selected = []
    for case in cases:
        if len(case.tasks) != 8:
            continue
        rows = [{"state": state, "label": "skip"} for state in project(case, "full_history")]
        if not any(row["state_truncated"] for row in encode_rows(agent, questions, rows, 512, agent.cfg["head_max_len"])):
            selected.append(case)
    if not selected:
        raise ValueError("Expected some covered eight-task requests")
    report = {"requests": len(selected), "panel_sha256": digest([asdict(case) for case in selected]), "settings": {}}
    for method, limit in (("full_history", 512), ("reference", 384)):
        states = [project(case, method) for case in selected]
        first_actions = []
        report["settings"][method] = {"max_len": limit, "batch_sizes": {}}
        with window(agent, limit):
            for batch_size in (1, 2, 4, 8):
                warm_start, _ = classify_states(agent, questions, states[0], policy, batch_size)
                if len(warm_start) != 8:
                    raise ValueError("Warmup input no longer fit the batch setting")
                elapsed, forward = [], []
                counters = Counter()
                sampled_memory = defaultdict(list)
                for index, state in enumerate(states):
                    start = perf_counter()
                    actions, timing = classify_states(agent, questions, state, policy, batch_size)
                    elapsed.append((perf_counter() - start) * 1000)
                    forward.append(timing["forward_ms"])
                    if len(actions) != 8:
                        raise ValueError("A batch setting changed input coverage")
                    if batch_size == 1:
                        first_actions.append(actions)
                    initial = first_actions[index]
                    counters["same_raw_action_rows_as_batch1"] += sum(
                        old["model_choice"] == new["model_choice"] for old, new in zip(initial, actions, strict=True))
                    counters["same_policy_action_rows_as_batch1"] += sum(
                        old["action"] == new["action"] for old, new in zip(initial, actions, strict=True))
                    counters["same_rounded_probability_rows_as_batch1"] += sum(
                        old["probabilities"] == new["probabilities"] for old, new in zip(initial, actions, strict=True))
                    counters["padded_forward_tokens"] += timing["padded_tokens"]
                    counters["forward_batches"] += timing["forward_batches"]
                    for key, value in memory_stats(agent.device).items():
                        sampled_memory[key].append(value)
                report["settings"][method]["batch_sizes"][str(batch_size)] = {
                    "p95_classifier_ms": p95(elapsed), "p95_forward_ms": p95(forward), **counters,
                    "maximum_post_request_memory_sample_mb": {key: round(max(samples), 2)
                                                              for key, samples in sampled_memory.items()},
                }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-only", action="store_true", help="Run the matched batch comparison only")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    start = perf_counter()
    agent = load_agent(args.model, args.device)
    cold_load_ms = (perf_counter() - start) * 1000
    if agent.cfg["max_len"] != WINDOWS[0]:
        raise ValueError("Expected the frozen 256-token checkpoint configuration")
    encoder_limit = agent.model.encoder.config.max_position_embeddings
    if WINDOWS[-1] > encoder_limit:
        raise ValueError("Requested window exceeds the encoder position limit")
    start = perf_counter()
    first, _ = classify_states(agent, questions, [[turn("把原句「样本已归档」改成标题")]], policy, 1)
    cold_classify_ms = (perf_counter() - start) * 1000
    if len(first) != 1:
        raise ValueError("Short smoke control did not forward")
    metadata = {}
    for name in ("model.safetensors", "schema.json", "policy.json", "rl_agent_config.json"):
        metadata[name] = sha(args.model / name)
    report = {
        "scope": "in-memory synthetic window sensitivity; no checkpoint edits, training, serving, or policy changes",
        "artifacts_sha256": metadata,
        "device": str(agent.device), "precision": "fp32", "batch_size": BATCH,
        "position_limit": encoder_limit, "head_max_len": agent.cfg["head_max_len"],
        "configurations": WINDOWS, "cold_load_ms": round(cold_load_ms, 2),
        "cold_first_classify_ms": round(cold_classify_ms, 2),
        "oversized_guard": verify_oversized_request(agent, questions, policy), "panels": {},
    }
    fresh = list(new_cases())
    if not args.batch_only:
        for panel, cases, methods in (
            ("previous", list(previous_cases()), ("full_history",)),
            ("fresh", fresh, ("full_history", "reference")),
        ):
            results = {}
            for method in methods:
                baseline = []
                results[method] = {}
                for limit in WINDOWS:
                    result, choices = evaluate(agent, questions, policy, cases, method, limit, baseline)
                    if panel == "fresh":
                        result["focus_evidence_pairs"] = paired_focus(cases, choices)
                    results[method][str(limit)] = result
            report["panels"][panel] = {"sha256": digest([asdict(case) for case in cases]),
                                       "requests": len(cases), "results": results}
    report["batch_comparison"] = batch_comparison(agent, questions, policy, fresh)
    if agent.cfg["max_len"] != WINDOWS[0] or sha(args.model / "rl_agent_config.json") != metadata["rl_agent_config.json"]:
        raise ValueError("Window experiment changed the stored checkpoint configuration")
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
