"""Replay revisions to shared user context through the real long-route classifier."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

from enterprise_router.long_route import classify_states
from enterprise_router.long_task import plan_request
from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.runtime import load_agent, load_deployment_policy, load_questions


FAMILIES = (
    ("榫头卡盒", "复核间隔", "回收标记", "六天", "蓝签"),
    ("圆脚料盘", "封存期限", "对接凭据", "三个月", "收货条"),
    ("稀孔试板", "首检时限", "复秤单位", "两天", "克"),
    ("单槽线盒", "登记渠道", "装箱衬纸", "值班簿", "薄纸"),
    ("软环辊轮", "冷却时长", "交接地点", "四十分钟", "南柜"),
    ("浅沿样瓶", "复称频次", "换签颜色", "每周两次", "灰色"),
)
OTHER_TASKS = (
    ("把原句「待装箱样品已登记」翻译成英文。", "skip"),
    ("查询公司的巡检漏项补录制度。", "retrieve"),
    ("刚才提到的另一件东西也要一起交吗？", "clarify"),
    ("读取演练面板此刻显示的排队数。", "skip"),
    ("列出内网值班手册中的夜间升级条件。", "retrieve"),
    ("把给定的两项金额 15 元和 7 元相加。", "skip"),
)
VARIANTS = ("neighbor_revision", "focus_revision", "assistant_proposal", "focus_pending", "focus_conflict")
STATUSES = {"随单原文": "skip", "查内网原件": "retrieve", "版本待确认": "clarify"}
KEY = re.compile(r"《(?P<subject>[^《》]+)》【(?P<field>[^【】]+)】")
RECORD = re.compile(KEY.pattern + r"当前依据：(?P<kind>随单原文「[^」]+」|查内网原件|版本待确认)。")


@dataclass(frozen=True)
class Case:
    family: str
    size: int
    variant: str
    history: tuple
    tasks: tuple
    labels: tuple
    expected_lines: tuple


def turn(content, role="user"):
    return {"role": role, "content": content}


def cases():
    for subject, main, other, first_value, second_value in FAMILIES:
        main_key, other_key = f"《{subject}》【{main}】", f"《{subject}》【{other}】"
        tasks = (f"核对{main_key}，给出现在适用的要求。", f"核对{other_key}，给出现在适用的要求。")
        initial = (f"{main_key}当前依据：随单原文「{first_value}」。", f"{other_key}当前依据：查内网原件。")
        neighbor_now = (f"{other_key}当前依据：随单原文「{second_value}」。",)
        external = (f"{main_key}当前依据：查内网原件。",)
        pending = (f"{main_key}当前依据：版本待确认。",)
        conflict = (f"{main_key}当前依据：随单原文「{first_value}」。", external[0])
        updates = (
            (initial, neighbor_now, "user", (initial[:1], neighbor_now), ("skip", "skip")),
            (initial, external, "user", (external, initial[1:]), ("retrieve", "retrieve")),
            ((external[0], initial[1]), initial[:1], "assistant", (external, initial[1:]), ("retrieve", "retrieve")),
            (initial, pending, "user", (pending, initial[1:]), ("clarify", "retrieve")),
            (initial, conflict, "user", (conflict, initial[1:]), ("clarify", "retrieve")),
        )
        for variant, (before, change, role, expected, labels) in zip(VARIANTS, updates, strict=True):
            if role == "assistant":
                history = (turn("\n".join(before)), turn("\n".join(change), role))
            else:
                history = (turn("\n".join(before)), turn("收到，等你确认变更。", "assistant"), turn("\n".join(change)))
            for size in (2, 4, 8):
                added = OTHER_TASKS[:size - 2]
                yield Case(subject, size, variant, history, (*tasks, *(text for text, _ in added)),
                           (*labels, *(action for _, action in added)), expected)


def project(history, task, method):
    target = KEY.search(task)
    if method == "full":
        return list(history), ()
    if target is None:
        return [], ()
    for item in reversed(history):
        if item["role"] != "user":
            continue
        lines = tuple(line for line in item["content"].splitlines() if (event := RECORD.fullmatch(line))
                      and event["subject"] == target["subject"]
                      and (method == "latest_object" or event["field"] == target["field"]))
        if lines:
            return [turn("\n".join(lines))], lines
    return [], ()


def explicit_choice(lines):
    """Interpret only the exact declarations recognized by this offline probe."""
    if not lines:
        return None
    kinds = {RECORD.fullmatch(line)["kind"] for line in lines}
    if len(kinds) != 1:
        return "clarify"
    kind, = kinds
    return STATUSES[kind.split("「", 1)[0]]


def audit_projection():
    history = [turn("《样件》【封条】当前依据：查内网原件。"),
               turn("《样件》【封条】当前依据：随单原文「灰签」。", "assistant"),
               turn("《样件》【柜位】当前依据：随单原文「南柜」。"),
               turn("转述旧说法：《样件》【封条】当前依据：随单原文「白签」。")]
    for task, expected in (("核对《样件》【封条】", "retrieve"), ("核对《样件》【价款】", None), ("核对价款", None)):
        _, lines = project(history, task, "latest_field")
        if explicit_choice(lines) != expected:
            raise ValueError("User role, field, or quoted record boundary was ignored")


def measure(group, case, actions):
    group["requests"] += 1
    group["tasks"] += case.size
    group["returned_actions"] += bool(actions)
    group["exact_requests"] += bool(actions) and tuple(actions) == case.labels
    group["focus_correct"] += bool(actions) and actions[0] == case.labels[0]
    group["neighbor_correct"] += bool(actions) and actions[1] == case.labels[1]
    group["other_correct"] += sum(label == action for label, action in zip(case.labels[2:], actions[2:]))
    for index, label in enumerate(case.labels):
        group[f"gold_{label}"] += 1
        group[f"correct_{label}"] += bool(actions) and actions[index] == label


def replay(agent, questions, policy, panel):
    methods = ("full", "latest_object", "latest_field")
    groups = defaultdict(lambda: defaultdict(Counter))
    projected_stats = defaultdict(Counter)
    timings = {method: defaultdict(list) for method in methods}
    for case in panel:
        content = "\n".join(f"{index}. {text}" for index, text in enumerate(case.tasks, 1))
        structure = plan_request(content, agent.tok, task_max_tokens=agent.cfg["max_len"])
        texts = tuple(row["text"] for row in structure["tasks"])
        if texts != case.tasks or any(row["shared_context"] or row["dependencies"] for row in structure["tasks"]):
            raise ValueError("Synthetic reference and real structural task projection differ")
        for method in methods:
            began = perf_counter()
            selected = [project(case.history, task, method) for task in texts]
            states = [[*past, turn(task)] for task, (past, _) in zip(texts, selected, strict=True)]
            decisions, _ = classify_states(agent, questions, states, policy, 4)
            timings[method][str(case.size)].append((perf_counter() - began) * 1000)
            actual = tuple(lines for _, lines in selected[:2])
            if method == "latest_field" and actual != case.expected_lines:
                raise ValueError(f"Valid scoped evidence was lost for {(case.family, case.variant)}")
            if method != "full":
                projected_stats[method]["focus_reference_exact"] += actual[0] == case.expected_lines[0]
                projected_stats[method]["neighbor_reference_exact"] += actual[1] == case.expected_lines[1]
            results = {f"{method}_raw": [row["model_choice"] for row in decisions],
                       f"{method}_policy": [row["action"] for row in decisions]}
            if method == "latest_field":
                overrides = tuple(explicit_choice(lines) for _, lines in selected[:2])
                results["explicit_field_policy"] = ([*overrides, *(row["action"] for row in decisions[2:])]
                                                     if decisions else [])
            for key, actions in results.items():
                for slice_name in ("overall", f"size_{case.size}", case.variant):
                    measure(groups[key][slice_name], case, actions)
    latencies = {method: {size: round(nearest_rank_percentile(values, .95), 2) for size, values in by_size.items()}
                 for method, by_size in timings.items()}
    return groups, projected_stats, latencies


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    audit_projection()
    panel = tuple(cases())
    files = ("model.safetensors", "rl_agent_config.json", "schema.json", "policy.json")
    provenance = {name: sha(args.model / name) for name in files}
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    began = perf_counter()
    agent = load_agent(args.model, args.device)
    load_ms = (perf_counter() - began) * 1000
    began = perf_counter()
    classify_states(agent, questions, [[turn("把原句「本地已就绪」改成简短提示。")]], policy, 1)
    first_ms = (perf_counter() - began) * 1000
    stats, selection, latencies = replay(agent, questions, policy, panel)
    if {name: sha(args.model / name) for name in files} != provenance:
        raise ValueError("Model inputs changed during classification")
    evidence = {
        "scope": "synthetic development; numbered tasks and explicit subject-field records; no calibration or formal evaluation",
        "device": str(agent.device), "precision": "fp32", "projection_device": "cpu",
        "checkpoint_inputs_sha256": provenance, "model_input_tokens": agent.cfg["max_len"],
        "families": len(FAMILIES), "requests": len(panel), "tasks": sum(case.size for case in panel),
        "panel_sha256": hashlib.sha256(json.dumps([asdict(case) for case in panel], sort_keys=True).encode()).hexdigest(),
        "cold_load_ms": round(load_ms, 2), "cold_first_classify_ms": round(first_ms, 2),
        "warm_projection_and_classification_p95_ms_by_size": latencies,
        "selected_evidence_exact": selection, "metrics": stats,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
