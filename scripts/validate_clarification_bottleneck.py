"""Check the clarification bottleneck with counterfactual replay and fresh language pairs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

from enterprise_router.long_route import classify_states
from enterprise_router.long_task import plan_request
from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.runtime import load_agent, load_deployment_policy, load_questions
from validate_local_capability_routing import TASKS, can_force_local, dispatch, panel, turn


FAMILIES = (
    ("把前面说的那一台复秤周期也告诉我。", "提到两台秤，我还在等现场确认用哪台。",
     "用弧架秤，周期是每周一次，把这条随单记录作为依据。", "用弧架秤，现行周期在未附的复秤规程里。"),
    ("顺便说一下刚提到那个容器的封存期限。", "两个容器都可能用，这次的对象还没有决定。",
     "这次是灰口罐，随单写的是封存二十天。", "对象就是灰口罐，封存期限只在内网的现行条款中。"),
    ("请补上刚才那批试样所需的留样份数。", "现在没有确认是哪一批试样，名单上有春批和秋批。",
     "定的是春批，这份随单说明要求留三份。", "选了春批，留样数量要查尚未附上的入库规范。"),
    ("那张票要保留多久，也一起答一下。", "借用票和领取票都在桌上，没有讲明要核对哪张。",
     "说的是借用票，已给规则写着保留八天。", "说的是借用票，期限按本期档案办法，本轮没给正文。"),
    ("麻烦说明上面那件货需要的温控范围。", "低温箱和常温箱属于不同货件，当前指的是哪件还未注明。",
     "确认是低温箱，交接说明已经给出范围二到四度。", "是低温箱，范围依据公司温控正式手册，目前未提供。"),
    ("把刚说的那个入口的复核时点补到结果里。", "东门和西门都可能是本次入口，还不能选定。",
     "这次是东门，刚收到的通知写明当天十点复核。", "入口是东门，复核时间以未随单提供的企业门禁规程为准。"),
    ("此前那台设备要配哪种校验片？也请列出来。", "高架机和台车机都在列表里，设备身份尚待核实。",
     "已确认为高架机，本消息把要求补齐，配银色校验片。", "设备已确认为高架机，校验片类别得查内网标准。"),
    ("再告诉我这次提到那组标签需要更新什么字段。", "候选有配送标签和回库标签，用户还没有选定当前组。",
     "当前是配送标签，配套材料已经写清只更新柜位。", "已经选定配送标签，字段列表需取本公司未随单给出的版本说明。"),
)
VARIANTS = ("unresolved", "supplied", "external", "assistant_guess")
LABELS = ("clarify", "skip", "retrieve", "clarify")
SCOPE = re.compile(r"^仅供第([1-8])项使用。")


def classified(plan, tasks, actions):
    return {**plan, "status": "classified_structural_only", "tasks": [
        {**task, "action": action, "retrieval_query": task["subtask_id"] if action == "retrieve" else None}
        for task, action in zip(tasks, actions, strict=True)
    ]}


def replay_original(agent, questions, policy):
    """Change only reference clarify actions after the same existing model prediction."""
    counts = defaultdict(Counter)
    for _, _, context, reference in panel():
        size = len(reference)
        content = "\n".join(f"{index}. {row['text']}" for index, row in enumerate(reference, 1))
        plan = plan_request(content, agent.tok, task_max_tokens=agent.cfg["max_len"])
        tasks = plan["tasks"]
        states = [[*([turn(context)] if context else []), turn(task["text"])] for task in tasks]
        decisions, _ = classify_states(agent, questions, states, policy, 4)
        baseline = ["skip" if can_force_local(task, index, context, size, "scoped_requirements") else decision["action"]
                    for index, (task, decision) in enumerate(zip(tasks, decisions, strict=True), 1)]
        oracle = ["clarify" if row["gold_action"] == "clarify" else action
                  for row, action in zip(reference, baseline, strict=True)]
        for method, actions in (("scoped_operations", baseline), ("replace_only_gold_clarify", oracle)):
            measured, _ = dispatch(classified(plan, tasks, actions), reference)
            counts[method][f"requests_{size}"] += 1
            counts[method][f"correct_{size}"] += measured["exact_outcome"]
            counts[method]["rag_calls"] += measured["retrieval_calls"]
            counts[method]["nonrag_attempts"] += sum(row["retrieval_attempted"] for row in measured["tasks"]
                                                    if row["gold_action"] != "retrieve")
    baseline = counts["scoped_operations"]
    if [baseline[f"correct_{size}"] for size in (2, 4, 8)] != [32, 0, 0] or baseline["rag_calls"] != 244:
        raise ValueError("The original scoped baseline differs from archived evidence")
    return counts


def fresh_panel():
    for family, (text, pending, inline, lookup) in enumerate(FAMILIES):
        for size in (2, 4, 8):
            focus = (family * 5 + size) % size + 1
            other = focus % size + 1
            companions = iter(TASKS[(family + index) % len(TASKS)][1] for index in range(size - 1))
            tasks = tuple(text if index == focus else next(companions) for index in range(1, size + 1))
            for index, (variant, label) in enumerate(zip(VARIANTS, LABELS, strict=True)):
                # The neighboring item deliberately contains a different evidence state.
                evidence = (pending, inline, lookup, pending)[index]
                neighbor = (inline, lookup, pending, lookup)[index]
                selected = turn(f"仅供第{focus}项使用。{evidence}")
                suggestion = []
                if variant == "assistant_guess":
                    suggestion.append({"role": "assistant", "content": f"仅供第{focus}项使用。我建议直接采用：{inline}"})
                history = [selected, *suggestion, turn(f"仅供第{other}项使用。{neighbor}")]
                yield family, size, focus, variant, label, tasks, history, selected


def view(history, focus, method):
    if method == "full_history":
        return history
    if method == "latest_user":
        return [next(row for row in reversed(history) if row["role"] == "user")]
    rows = [row for row in history if (match := SCOPE.match(row["content"])) and int(match[1]) == focus]
    if method == "scoped_with_assistant":
        return rows
    return [row for row in rows if row["role"] == "user"]


def fresh_replay(agent, questions, policy, cases):
    methods = ("full_history", "latest_user", "scoped_with_assistant", "scoped_user")
    predictions = defaultdict(dict)
    by_variant = defaultdict(Counter)
    timing = defaultdict(list)
    for family, size, focus, variant, label, tasks, history, source in cases:
        content = "\n".join(f"{index}. {text}" for index, text in enumerate(tasks, 1))
        plan = plan_request(content, agent.tok, task_max_tokens=agent.cfg["max_len"])
        if tuple(row["text"] for row in plan["tasks"]) != tasks:
            raise ValueError("Synthetic input is not reconstructed by the real task planner")
        projected = [view(history, focus, method) for method in methods]
        if projected[-1] != [source] or projected[1] == [source]:
            raise ValueError("Fresh contrast did not isolate scope and source role")
        states = [[*context, turn(tasks[focus - 1])] for context in projected]
        began = perf_counter()
        decisions, _ = classify_states(agent, questions, states, policy, 4)
        if not decisions:
            # Keep the coverage check while recovering the other experimental views.
            decisions = []
            for state in states:
                individual, _ = classify_states(agent, questions, [state], policy, 1)
                decisions.append(individual[0] if individual else {})
        timing[str(size)].append((perf_counter() - began) * 1000)
        if len(decisions) != len(methods):
            raise ValueError("Missing focus decisions")
        for method, decision in zip(methods, decisions, strict=True):
            for mode, field in (("raw", "model_choice"), ("policy", "action")):
                key = f"{method}_{mode}"
                action = decision.get(field)
                predictions[key][(family, size, variant)] = action == label
                by_variant[key][f"{variant}_correct"] += action == label
                by_variant[key]["coverage_blocked"] += action is None
                if label == "clarify":
                    by_variant[key]["clarify_predicted_retrieve"] += action == "retrieve"
                if label != "clarify":
                    by_variant[key]["resolved_predicted_clarify"] += action == "clarify"
    paired = {key: {"all_three_contexts_correct": sum(all(rows[(family, size, variant)] for variant in VARIANTS[:3])
                                                     for family in range(len(FAMILIES)) for size in (2, 4, 8)),
                    "by_variant": by_variant[key]} for key, rows in predictions.items()}
    return paired, {size: round(nearest_rank_percentile(values, .95), 2) for size, values in timing.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    began = perf_counter()
    agent = load_agent(args.model, args.device)
    load_ms = (perf_counter() - began) * 1000
    began = perf_counter()
    classify_states(agent, questions, [[turn(TASKS[0][1])]], policy, 1)
    first_ms = (perf_counter() - began) * 1000
    original = replay_original(agent, questions, policy)
    panel_rows = tuple(fresh_panel())
    paired, timing = fresh_replay(agent, questions, policy, panel_rows)
    with (args.model / "model.safetensors").open("rb") as stream:
        checkpoint = hashlib.file_digest(stream, "sha256").hexdigest()
    evidence = {
        "scope": "synthetic development; actual checkpoint, older synthetic dispatch counterfactual and fresh focus action pairs",
        "device": str(agent.device), "precision": "fp32", "cold_load_ms": round(load_ms, 2),
        "cold_first_classify_ms": round(first_ms, 2), "checkpoint_sha256": checkpoint,
        "original_panel": original, "fresh_families": len(FAMILIES), "fresh_requests": len(panel_rows),
        "fresh_panel_sha256": hashlib.sha256(json.dumps(panel_rows, sort_keys=True).encode()).hexdigest(),
        "fresh_focus_decisions": paired, "warm_p95_ms_four_focus_views_per_batch_by_size": timing,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
