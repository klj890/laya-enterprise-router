"""Compare budgeted history selection and record linkage on synthetic long routing."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import re
from time import perf_counter

from enterprise_router.long_route import classify_states
from enterprise_router.runtime import LABELS, encode_rows, load_agent, load_deployment_policy, load_questions
from validate_crossed_evidence_relevance import digest
from validate_integrated_long_route import EXTRA_HISTORY, UNRELATED, cases as integrated_cases, sha, turn


RECORD = re.compile(r"(?<![A-Z0-9-])[A-Z]{2,5}-[0-9]{2,5}(?![A-Z0-9-])")
HAN = re.compile(r"[\u3400-\u9fff]+")
ARMS = ("full_history", "recent", "lexical", "linked", "reference")
COMPACT = ("linked_compact", "reference_compact")
VARIANTS = ("direct_id", "transitive_id", "implicit_reference", "oversized_component", "higher_overlap_decoy")
DOMAINS = (
    ("baskets", "带绳篮", "致密篮", "散孔篮", "返库时的标签颜色", "蓝色", "灰色"),
    ("taper", "锥头工装", "细肩件", "宽肩件", "转场使用的挡块", "短挡片", "长挡片"),
    ("gauges", "比对规", "内格规", "外格规", "离架后的保护时间", "三分钟", "六分钟"),
    ("grips", "锁握手柄", "左束柄", "右束柄", "套装时的隔离片", "黄片", "白片"),
    ("lids", "封台盖", "平沿盖", "斜口盖", "装箱时放入哪种托盘", "横槽托盘", "双孔托盘"),
    ("clamp", "临时夹具", "钩式夹", "环式夹", "拆封后应附的凭证", "接收回单", "查验标签"),
    ("sleeve", "搬运套筒", "高边套", "低边套", "清洗用的水温", "二十度", "三十度"),
    ("film", "示色光膜", "素边膜", "凸棱膜", "入柜前需要的样张数", "两张", "四张"),
)


@dataclass(frozen=True)
class Task:
    text: str
    label: str
    reference: tuple[int, ...] = ()


@dataclass(frozen=True)
class Case:
    family: str
    variant: str
    history: tuple[str, ...]
    tasks: tuple[Task, ...]


def previous_cases():
    for scenario in integrated_cases():
        tasks = tuple(Task(task.text, task.label, (1,) if index == 0 else ())
                      for index, task in enumerate(scenario.tasks))
        yield Case(scenario.family, scenario.variant, (scenario.background, scenario.evidence), tasks)


def new_cases():
    for index, (family, topic, first, second, field, first_value, second_value) in enumerate(DOMAINS):
        active_id, archive_id = f"WK-{140 + index}", f"AR-{240 + index}"
        task_text = f"按本次办法说明这批{topic}{field}"
        helpers = (
            Task(f"把牌面「{topic}检验完毕」译成英文", "skip"),
            Task(f"读取{topic}实时巡检表的当班记录数", "skip"),
            Task(f"查单位内部失效{topic}编号的销账办法", "retrieve"),
            Task(f"将原句「{topic}已经复点」改为口语", "skip"),
            Task(f"检查那一份没有提供的{topic}台账是否漏列编号", "clarify"),
            Task(f"读取演示台此刻的{topic}传感数值", "skip"),
            Task(f"核对库房规定的{topic}捆扎与封装边界", "retrieve"),
        )
        for size_index, size in enumerate((2, 4, 8)):
            mode = VARIANTS[(index + size_index) % len(VARIANTS)]
            record = archive_id if mode == "transitive_id" else "" if mode == "implicit_reference" else active_id
            for provided in (True, False):
                old = (f"{record}签发附件对应两型：{first}用{first_value}，{second}用{second_value}。"
                       if provided else f"{record}签发附件只列对象{first}和{second}。具体值留在内网原件，当前附件没有。")
                history = [old, UNRELATED, EXTRA_HISTORY]
                required = [0]
                if mode == "transitive_id":
                    required.append(len(history))
                    history.append(f"工票{active_id}与归档签发附件{archive_id}为同一事项，后者的两型对照仍有效。")
                if mode == "oversized_component":
                    history.extend(f"工票{active_id}关联的第{item}条归档记录。{UNRELATED}" for item in range(3))
                if mode == "implicit_reference":
                    current = f"这批{topic}已签给{second}，按前面两型的对照办。"
                else:
                    current = f"{topic}的{field}以工票{active_id}为准，本次{topic}已签给{second}。"
                required.append(len(history))
                history.append(current)
                if mode == "higher_overlap_decoy":
                    history.append(f"演练投影片曾提问「{task_text}」。这句是旧演练的标题。")
                else:
                    history.append("附带旧事项抄录了一份值守表，当前未重新排班。")
                focus = Task(task_text, "skip" if provided else "retrieve", tuple(required))
                variant = f"{mode}:{'provided' if provided else 'missing'}"
                yield Case(family, variant, tuple(history), (focus, *helpers[:size - 1]))


def bigrams(text):
    return {segment[i:i + 2] for segment in HAN.findall(text) for i in range(len(segment) - 1)}


def lexical_order(history, text):
    words = bigrams(text)
    counts = [len(bigrams(passage) & words) for passage in history]
    return sorted((index for index, count in enumerate(counts) if count), key=lambda index: (counts[index], index), reverse=True)


def component(seed, records):
    selected = {seed}
    anchors = set(records[seed])
    while True:
        new = {index for index, ids in enumerate(records) if ids & anchors} - selected
        if not new:
            return selected
        selected.update(new)
        anchors.update(*(records[index] for index in new))


def select(history, task, method, fits):
    if method == "full_history":
        return tuple(range(len(history)))
    if method == "reference":
        return task.reference
    if not fits(()):
        return None
    ranked = list(range(len(history) - 1, -1, -1)) if method == "recent" else lexical_order(history, task.text)
    if not ranked:
        return ()
    selected = set()
    if method == "linked":
        records = [set(RECORD.findall(text)) for text in history]
        if records[ranked[0]]:
            connected = tuple(sorted(component(ranked[0], records)))
            return connected if fits(connected) else None
    for index in ranked:
        trial = tuple(sorted(selected | {index}))
        if fits(trial):
            selected.add(index)
    return tuple(sorted(selected))


def evaluate(agent, questions, policy, samples, methods):
    reports = {}
    for method in methods:
        compact = method in COMPACT
        selection = method.removesuffix("_compact")
        groups = defaultdict(Counter)
        by_variant = defaultdict(Counter)
        latencies = []
        for case in samples:
            budget_start = perf_counter()
            states = []
            references_kept, rejected_projection = 0, False
            totals = groups[str(len(case.tasks))]
            variant = by_variant[case.variant]
            for task in case.tasks:
                def state(indices):
                    fragments = [case.history[index] for index in indices]
                    if compact and fragments:
                        fragments = ["\n".join(fragments)]
                    return [*(turn(fragment) for fragment in fragments), turn(task.text)]

                def fits(indices):
                    item, = encode_rows(agent, questions, [{"state": state(indices), "label": "skip"}],
                                        agent.cfg["max_len"], agent.cfg["head_max_len"])
                    return not item["state_truncated"]

                selected = select(case.history, task, selection, fits)
                rejected_projection |= selected is None
                kept = sum(index in (selected or ()) for index in task.reference)
                references_kept += kept
                for bucket in (totals, variant):
                    bucket["reference_turns"] += len(task.reference)
                    bucket["selected_reference_turns_before_request_gate"] += kept
                    bucket["projection_blocked_tasks"] += selected is None
                    bucket["history_turns_kept_before_request_gate"] += len(selected or ())
                if selected is not None:
                    states.append(state(selected))
            projection_ms = (perf_counter() - budget_start) * 1000
            picks, timing = ([], {"forward_batches": 0}) if rejected_projection else classify_states(
                agent, questions, states, policy, 4)
            latencies.append(projection_ms)
            required = sum(len(task.reference) for task in case.tasks)
            for bucket in (totals, variant):
                bucket["requests"] += 1
                bucket["tasks"] += len(case.tasks)
                bucket["requests_with_actions"] += bool(picks)
                bucket["forward_batches"] += timing["forward_batches"]
                bucket["accepted_with_missing_reference_turns"] += bool(picks) and references_kept != required
                bucket["accepted_missing_reference_turns"] += required - references_kept if picks else 0
                for name, key in (("raw", "model_choice"), ("policy", "action")):
                    exact = [task.label == pick[key] for task, pick in zip(case.tasks, picks)]
                    bucket[f"{name}_all_actions_correct"] += len(exact) == len(case.tasks) and all(exact)
                    bucket[f"{name}_actions_correct"] += sum(exact)
                    bucket[f"{name}_focus_correct"] += bool(exact) and exact[0]
                for label in LABELS:
                    bucket[f"reference_{label}"] += sum(task.label == label for task in case.tasks)
                    bucket[f"policy_correct_{label}"] += sum(task.label == label == pick["action"]
                                                            for task, pick in zip(case.tasks, picks))
        ordered = sorted(latencies)
        reports[method] = {"by_task_count": groups, "by_variant": by_variant,
                           "warm_serial_projection_cpu_p95_ms": round(ordered[(95 * len(ordered) + 99) // 100 - 1], 2)}
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-only", action="store_true", help="Replay only the same-role packing controls")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    previous, fresh = list(previous_cases()), list(new_cases())
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    start = perf_counter()
    agent = load_agent(args.model, args.device)
    cold_ms = (perf_counter() - start) * 1000
    first = perf_counter()
    classify_states(agent, questions, [[turn("把原句「状态已同步」改写为简短通知")]], policy, 1)
    first_ms = (perf_counter() - first) * 1000
    report = {
        "scope": "offline synthetic development; current numbered task text supplied; actual classification and context guard",
        "checkpoint_sha256": sha(args.model / "model.safetensors"), "policy_sha256": sha(args.model / "policy.json"),
        "device": str(agent.device), "precision": "fp32", "selector_device": "cpu",
        "cold_load_ms": round(cold_ms, 2), "cold_first_classify_ms": round(first_ms, 2),
        "max_len": agent.cfg["max_len"], "head_max_len": agent.cfg["head_max_len"], "panels": {},
    }
    methods = COMPACT if args.compact_only else (*ARMS, *COMPACT)
    for name, panel in (("previous", previous), ("fresh", fresh)):
        report["panels"][name] = {
            "sha256": digest([asdict(case) for case in panel]),
            "requests": len(panel), "subtasks": sum(len(case.tasks) for case in panel),
            "results": evaluate(agent, questions, policy, panel, methods),
        }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
