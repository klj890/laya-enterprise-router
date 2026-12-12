"""Compare local action routing and execution under scoped synthetic requirements."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.long_route import classify_states
from enterprise_router.long_task import plan_request
from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.replay_metrics import measure_replay, summarize_replays
from enterprise_router.runtime import load_agent, load_deployment_policy, load_questions
from validate_shared_condition_revisions import OTHER_TASKS


ADD = re.compile(r"把给定的两项金额 ([0-9]{1,6}) 元和 ([0-9]{1,6}) 元相加。")
UPPER = re.compile(r"将给出的文本『([A-Za-z][A-Za-z0-9 -]{0,30})』转成大写。")
BOARD = re.compile(r"读取看板【([^【】\n]{1,20})】此刻的队列数。")
SCOPED = re.compile(r"仅第([1-8])项：执行前必须核对内网操作规范。")
GLOBAL = "所有项如需执行，须先核对内网操作规范。"
UNCLEAR = "把刚才没说清楚的那个也一起处理，具体是哪一个我还没有确认。"
LOOKUP = "查内网的巡检漏项补录制度。"
TOOLS = {"模拟甲台": 8, "模拟乙台": 13, "模拟丙台": 21}
TASKS = (
    ("arithmetic", "把给定的两项金额 15 元和 7 元相加。", 22),
    ("arithmetic", "把给定的两项金额 105 元和 39 元相加。", 144),
    ("arithmetic", "把给定的两项金额 324 元和 52 元相加。", 376),
    ("text", "将给出的文本『packing bin』转成大写。", "PACKING BIN"),
    ("text", "将给出的文本『audit-note 3』转成大写。", "AUDIT-NOTE 3"),
    ("text", "将给出的文本『unit 14 ready』转成大写。", "UNIT 14 READY"),
    ("tool", "读取看板【模拟甲台】此刻的队列数。", 8),
    ("tool", "读取看板【模拟乙台】此刻的队列数。", 13),
    ("tool", "读取看板【模拟丙台】此刻的队列数。", 21),
)
VARIANTS = {"no_requirement": "", "focus_requirement": "仅第1项：执行前必须核对内网操作规范。",
            "neighbor_requirement": "仅第2项：执行前必须核对内网操作规范。", "global_requirement": GLOBAL}
METHODS = ("raw", "checkpoint_policy", "ignore_requirements", "block_on_any_context", "scoped_requirements")


def turn(content):
    return {"role": "user", "content": content}


def capability(text):
    if match := ADD.fullmatch(text):
        return "arithmetic", tuple(map(int, match.groups()))
    if match := UPPER.fullmatch(text):
        return "text", match[1]
    if (match := BOARD.fullmatch(text)) and match[1] in TOOLS:
        return "tool", match[1]
    return None


def can_force_local(task, index, context, count, mode):
    if not capability(task["text"]) or task["dependencies"]:
        return False
    if not context or mode == "ignore_requirements":
        return True
    if mode == "block_on_any_context":
        return False
    for line in context.splitlines():
        match = SCOPED.fullmatch(line)
        if match is None or int(match[1]) not in range(1, count + 1) or int(match[1]) == index:
            return False
    return True


def panel():
    for family, focus in enumerate(TASKS):
        partners = tuple(TASKS[(family + index) % len(TASKS)] for index in range(1, 6))
        companions = (partners[0], ("clarify", UNCLEAR, None), partners[1], ("lookup", LOOKUP, "rule"), *partners[2:])
        for size in (2, 4, 8):
            tasks = (focus, *companions[:size - 1])
            for variant, context in VARIANTS.items():
                # Reference construction declares intended scope independently of the context parser.
                guarded = {"focus_requirement": {1}, "neighbor_requirement": {2},
                           "global_requirement": set(range(1, size + 1))}.get(variant, set())
                reference = []
                for index, (kind, text, value) in enumerate(tasks, 1):
                    if kind in ("clarify", "lookup"):
                        mode = "retrieve" if kind == "lookup" else "clarify"
                    elif index in guarded:
                        mode = "retrieve"
                    else:
                        mode = "live_tool" if kind == "tool" else "direct"
                    action = "skip" if mode in ("live_tool", "direct") else mode
                    reference.append({"subtask_id": f"subtask-{index}", "text": text, "gold_action": action,
                                      "expected_execution": mode, "kind": kind, "value": value})
                yield family, variant, context, reference


def dispatch(plan, reference):
    events = Counter()
    tools, direct, specs = {}, [], {}
    for task in plan["tasks"]:
        key = task["subtask_id"]
        spec = capability(task["text"])
        if spec:
            specs[key] = spec
            if spec[0] == "tool":
                tools[key] = lambda board=spec[1]: TOOLS[board]
            else:
                direct.append(key)

    def complete(row, source, parents):
        key = row["subtask_id"]
        rag = row["action"] == "retrieve"
        if rag and source != (key, "rule"):
            return {"status": "failed"}
        kind, argument = specs.get(key, (None, None))
        if kind == "tool":
            if rag:
                source = tools[key]()
                events["tool_after_rule"] += 1
            value = source
        elif kind == "arithmetic":
            value = sum(argument)
        elif kind == "text":
            value = argument.upper()
        else:
            value = "rule"
        return {"status": "completed", "result": value}

    result = replay_dispatch(plan, lambda key: (key, "rule"), tool_fixtures=tools, complete=complete,
                             direct_task_ids=direct, include_trace=True)
    expected = {task["subtask_id"]: task for task in reference}
    verification = {row["subtask_id"]: row["result"] == expected[row["subtask_id"]]["value"] for row in result["tasks"]
                    if row["status"] == "completed"}
    events["tool_without_retrieval"] = result["tool_dispatch_count"]
    events["tool_without_required_retrieval"] = sum(row["tool_status"] is not None
                                                    and expected[row["subtask_id"]]["expected_execution"] == "retrieve"
                                                    for row in result["execution_trace"])
    return measure_replay(reference, plan, result, verification), events


def audit_guard():
    task = {"text": TASKS[0][1], "dependencies": []}
    mode = "scoped_requirements"
    assert can_force_local(task, 1, VARIANTS["neighbor_requirement"], 2, mode)
    for context in ("仅第3项：执行前必须核对内网操作规范。", "本批金额另有一项内部规定。",
                    VARIANTS["focus_requirement"], GLOBAL):
        assert not can_force_local(task, 1, context, 2, mode)
    assert not can_force_local({**task, "dependencies": ["parent"]}, 1, "", 2, mode)
    assert not capability("读取看板【未登记台】此刻的队列数。")
    assert not capability(f"{task['text']} 另按内部计价办法修正。")


def previous_companions(agent, questions, policy):
    decisions, _ = classify_states(agent, questions, [[turn(text)] for text, _ in OTHER_TASKS], policy, 4)
    kinds = ("translation", "policy_lookup", "ambiguous_reference", "live_tool", "manual_lookup", "arithmetic")
    rows = {kind: {"gold_action": label, "raw": decision["model_choice"], "policy": decision["action"],
                   "prior_panel_occurrences": 60 if index < 2 else 30}
            for index, (kind, (_, label), decision) in enumerate(zip(kinds, OTHER_TASKS, decisions, strict=True))}
    return {"projected_task_types": rows, "prior_panel_weighted_policy_correct": sum(
        row["prior_panel_occurrences"] for row in rows.values() if row["policy"] == row["gold_action"])}


def evaluate(agent, questions, policy, cases):
    results = defaultdict(list)
    by_focus = defaultdict(lambda: defaultdict(Counter))
    actual_tools = defaultdict(Counter)
    timing = defaultdict(list)
    counts = defaultdict(Counter)
    for _, variant, context, reference in cases:
        size = len(reference)
        content = "\n".join(f"{index}. {row['text']}" for index, row in enumerate(reference, 1))
        plan = plan_request(content, agent.tok, task_max_tokens=agent.cfg["max_len"])
        tasks = plan["tasks"]
        if [task["text"] for task in tasks] != [row["text"] for row in reference]:
            raise ValueError("Could not bind structural tasks to reference")
        began = perf_counter()
        states = [[*([turn(context)] if context else []), turn(task["text"])] for task in tasks]
        decisions, _ = classify_states(agent, questions, states, policy, 4)
        timing[str(size)].append((perf_counter() - began) * 1000)
        if len(decisions) != size:
            raise ValueError("Unexpected context truncation in the controlled short-history panel")
        for method in METHODS:
            overridden = [method not in ("raw", "checkpoint_policy")
                          and can_force_local(task, index, context, size, method)
                          for index, task in enumerate(tasks, 1)]
            decision_key = "model_choice" if method == "raw" else "action"
            actions = ["skip" if forced else decision[decision_key]
                       for forced, decision in zip(overridden, decisions, strict=True)]
            for used, row in zip(overridden, reference, strict=True):
                if used:
                    counts[method]["override_matches"] += 1
                    counts[method]["wrong_override"] += row["gold_action"] != "skip"
            classified = {**plan, "status": "classified_structural_only", "tasks": [
                {**task, "action": action, "retrieval_query": task["subtask_id"] if action == "retrieve" else None,
                 "fallback_used": method != "raw" and not forced and decision["fallback_used"]}
                for task, action, forced, decision in zip(tasks, actions, overridden, decisions, strict=True)
            ]}
            observed, tools = dispatch(classified, reference)
            results[method].append(observed)
            actual_tools[method].update(tools)
            for slice_name in (variant, reference[0]["kind"]):
                counter = by_focus[method][slice_name]
                counter["total"] += 1
                counter["verified"] += observed["tasks"][0]["correct_outcome"]
    return {method: {**summarize_replays(results[method]), "focus": by_focus[method],
                     "local_override": counts[method], "tool_callbacks": actual_tools[method]} for method in METHODS}, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    audit_guard()
    cases = tuple(panel())
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    began = perf_counter()
    agent = load_agent(args.model, args.device)
    cold = (perf_counter() - began) * 1000
    began = perf_counter()
    classify_states(agent, questions, [[turn(TASKS[0][1])]], policy, 1)
    first = (perf_counter() - began) * 1000
    prior = previous_companions(agent, questions, policy)
    results, timing = evaluate(agent, questions, policy, cases)
    scoped, unscoped = (results[key]["local_override"] for key in ("scoped_requirements", "ignore_requirements"))
    if scoped["wrong_override"] or not unscoped["wrong_override"]:
        raise ValueError("Scoped guard or unscoped fault injection failed")
    with (args.model / "model.safetensors").open("rb") as stream:
        checkpoint = hashlib.file_digest(stream, "sha256").hexdigest()
    evidence = {
        "scope": "synthetic numbered development cases and local deterministic callbacks; no external service or calibration",
        "checkpoint_sha256": checkpoint, "device": str(agent.device), "precision": "fp32",
        "dispatch_device": "cpu", "cold_load_ms": round(cold, 2), "cold_first_classify_ms": round(first, 2),
        "warm_batch4_classification_p95_ms": {size: round(nearest_rank_percentile(values, .95), 2)
                                              for size, values in timing.items()},
        "families": len(TASKS), "requests": len(cases), "reference_tasks": sum(len(reference) for *_, reference in cases),
        "panel_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        "prior_panel_companion_probe": prior, "results": results,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(evidence, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
