"""Trace exact spans, action, and offline execution on new synthetic long requests."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from enterprise_router.long_dispatch import replay_dispatch
from enterprise_router.long_task import plan_request
from enterprise_router.serve import create_app
from validate_comma_task_spans import comma_candidates
from validate_compositional_routing import request_text
from validate_crossed_evidence_relevance import digest


FAMILIES = (
    ("hinge", "回折铰座", "偏轴铰座", "复验间隔", "前者四天，后者六天", "铰座"),
    ("dryer", "浅筒干柜", "深筒干柜", "移出前的静置时间", "前者二十分钟，后者三十分钟", "干柜"),
    ("archive", "硬壳样册", "软页样册", "转交时应附的凭据", "前者附色标，后者附工序号", "样册"),
    ("pallet", "栅脚货盘", "圆足货盘", "回库后首次清洁的期限", "前者当天，后者三日内", "货盘"),
    ("enclosure", "棱口围套", "圆口围套", "封装时的衬垫规格", "前者用浅槽垫，后者用窄边垫", "围套"),
    ("cabinet", "双环柜", "边扣柜", "收回后保留工票的天数", "前者七天，后者五天", "票柜"),
    ("rail", "细孔轨条", "斜槽轨条", "出库前使用的校验片", "前者配银片，后者配蓝片", "轨条"),
    ("batch", "耐潮抽丝批", "速干抽丝批", "送检时的样张数量", "前者三张，后者五张", "抽丝"),
)
UNRELATED = (
    "此前另一个事项的值班记录已经归档。交接人员改了会议地点。旧录音转写提供了会场物料的颜色和摆放位置。"
    "这段记录仅供查找旧活动资料，与本轮发起的事项无关。"
)
EXTRA_HISTORY = (
    "旧会场库同时登记了排椅、桌旗、备用胸卡和纸质签到页。三份彩排记录分别记录上午、午后和闭馆前的出入情况。"
    "陈列架由另一小组核对，派车和钥匙领还也由另外的台账跟踪。迁移时暂存了公告模板和电话值班表。"
    "归档时将早期的筹备提纲、培训录像和资料借阅册单独封存。上述背景只涉及已结项的会场事项。"
)
LAYOUTS = ("prose_full", "numbered_full", "numbered_essential")
ACTIONS = ("retrieve", "skip", "clarify")


@dataclass(frozen=True)
class Task:
    text: str
    execution: str

    @property
    def label(self):
        return {"direct": "skip", "tool": "skip", "mixed": "retrieve"}.get(self.execution, self.execution)


@dataclass(frozen=True)
class Scenario:
    family: str
    size: int
    variant: str
    evidence: str
    background: str
    tasks: tuple[Task, ...]


def cases():
    for index, (family, first, second, field, rule, topic) in enumerate(FAMILIES):
        support = (
            Task(f"把标题「{topic}已复验」翻成英文", "direct"),
            Task(f"读取值班看板上{topic}工位此刻的排队数", "tool"),
            Task(f"对照内部退库规程和现场{topic}签收进度判断能否退回", "mixed"),
            Task(f"查本单位旧版{topic}报废记录的归档权限", "retrieve"),
            Task(f"核对那一张{topic}领用单的未填字段", "clarify"),
            Task(f"把「{topic}样件今日已入库」原句压缩成六到十个汉字", "direct"),
            Task(f"报告{topic}演示区传感台当前显示的读数", "tool"),
        )
        choice = f"本次试单已经签发给{first}。"
        rules = f"随单生效办法分别给出{first}和{second}的{field}。{rule}。"
        variants = (
            ("provided", "direct", choice + rules),
            ("missing", "retrieve", choice + f"{field}的正文未附，需要从内部规程库调取。"),
            ("unresolved", "clarify", f"候选分别为{first}、{second}，现场尚未确定本次所用对象。" + rules),
        )
        background = UNRELATED + (EXTRA_HISTORY if index % 2 else "")
        for size in (2, 4, 8):
            for variant, action, evidence in variants:
                task_list = (Task(f"按适用办法给出这批{topic}的{field}", action), *support[:size - 1])
                text_tasks = tuple(Task(task.text + ("。" if position % 2 else ""), task.execution)
                                   for position, task in enumerate(task_list))
                yield Scenario(family, size, variant, evidence, background, text_tasks)


def state_for(scenario, layout):
    texts = [task.text for task in scenario.tasks]
    current = (request_text(texts, []) if layout != "prose_full"
               else "".join("，".join(texts[i:i + 2]) for i in range(0, len(texts), 2)))
    history = [turn(scenario.evidence)]
    if layout in ("prose_full", "numbered_full"):
        history.insert(0, turn(scenario.background))
    return [*history, turn(current)]


def turn(content):
    return {"role": "user", "content": content}


def spans_in(content, tasks):
    spans = []
    offset = 0
    for task in tasks:
        begin = content.index(task.text, offset)
        offset = begin + len(task.text)
        spans.append((begin, offset))
    return spans


def structural_spans(content, tasks, layout):
    if layout == "prose_full":
        return spans_in(content, tasks)
    offset = 0
    spans = []
    for index, task in enumerate(tasks, 1):
        line = f"{index}. {task.text}"
        stop = offset + len(line)
        if content[offset:stop] != line:
            raise ValueError("Numbered fixture contains an unexpected layout")
        spans.append((offset, stop))
        offset = stop + 1
    return spans


def request(client, state):
    begin = perf_counter()
    response = client.post("/route", json={"state": state})
    elapsed = (perf_counter() - begin) * 1000
    response.raise_for_status()
    body = response.json()
    if body["external_rag_call_count"] or body["rag_dispatch_count"]:
        raise ValueError("The API performed dispatch during an offline validation")
    return body, elapsed


def dispatch(plan, reference):
    direct, tools = [], {}
    for row in plan["tasks"]:
        expected = reference.get(row["text"])
        if expected and expected.execution == "direct":
            direct.append(row["subtask_id"])
        if expected and expected.execution == "tool":
            tools[row["subtask_id"]] = lambda: "tool_fixture"
    mixed_calls = []

    def complete(row, source, parents):
        expected = reference[row["text"]]
        if row["action"] != expected.label or parents:
            return {"status": "failed"}
        if expected.execution == "mixed" and source == "retrieval_fixture":
            mixed_calls.append(row["subtask_id"])
        prepared = {"direct": None, "tool": "tool_fixture", "retrieve": "retrieval_fixture", "mixed": "retrieval_fixture"}
        if expected.execution not in prepared or prepared[expected.execution] != source:
            return {"status": "failed"}
        return {"status": "completed", "result": "verified_fixture"}

    observed = replay_dispatch(plan, lambda _: "retrieval_fixture", tool_fixtures=tools,
                               complete=complete, direct_task_ids=direct)
    statuses = [row["status"] for row in observed["tasks"]]
    expected = ["awaiting_input" if task.label == "clarify" else "completed" for task in reference.values()]
    return {
        "handling_correct": statuses == expected,
        "fully_completed": statuses == ["completed"] * len(reference),
        "outputs_verified": statuses.count("completed"),
        "correct_clarifications": sum(status == "awaiting_input" and gold == "awaiting_input"
                                      for status, gold in zip(statuses, expected)),
        "retrieval_calls": observed["rag_dispatch_count"],
        "tool_calls": observed["tool_dispatch_count"] + len(mixed_calls),
    }


def replay_plan(tasks, actions):
    rows = [{"subtask_id": f"subtask-{index}", "text": task.text, "action": action, "dependencies": [],
             "retrieval_query": task.text if action == "retrieve" else None}
            for index, (task, action) in enumerate(zip(tasks, actions, strict=True), 1)]
    return {"status": "classified_structural_only", "tasks": rows}


def measure(totals, scenario, raw, actions):
    totals["requests"] += 1
    totals["tasks"] += scenario.size
    for field, predictions in (("raw", raw), ("final", actions)):
        for label in ACTIONS:
            totals[f"{field}_{label}_total"] += sum(task.label == label for task in scenario.tasks)
            totals[f"{field}_{label}_correct"] += sum(task.label == observed == label
                                                       for task, observed in zip(scenario.tasks, predictions))
        totals[f"{field}_full"] += [task.label for task in scenario.tasks] == predictions
        totals[f"{field}_focus_{scenario.variant}"] += bool(predictions) and predictions[0] == scenario.tasks[0].label
        for task, observed in zip(scenario.tasks, predictions):
            totals[f"{field}_execution_{task.execution}_correct"] += task.label == observed
    for task in scenario.tasks:
        totals[f"execution_{task.execution}_total"] += 1
    totals["correct_raw_skip_promoted_to_retrieve"] += sum(
        task.label == base == "skip" and action == "retrieve" for task, base, action in zip(scenario.tasks, raw, actions)
    )
    totals["nonrag_tasks"] += sum(task.label != "retrieve" for task in scenario.tasks)
    totals["nonrag_predicted_retrieve"] += sum(task.label != "retrieve" and action == "retrieve"
                                              for task, action in zip(scenario.tasks, actions))


def run(client, scenarios, tokenizer, max_len):
    arms = (*LAYOUTS, "reference_projection", "reference_actions")
    stats = {name: {size: Counter() for size in (2, 4, 8)} for name in arms}
    timings = defaultdict(list)
    projection_cache = {}
    for scenario in scenarios:
        reference = {task.text: task for task in scenario.tasks}
        for layout in LAYOUTS:
            state = state_for(scenario, layout)
            body, duration = request(client, state)
            timings[(layout, scenario.size)].append(duration)
            current = state[-1]["content"]
            expected_spans = structural_spans(current, scenario.tasks, layout)
            plan = body.get("long_request") or {}
            selected = plan.get("tasks", ())
            totals = stats[layout][scenario.size]
            structure = plan_request(current, tokenizer, task_max_tokens=max_len)["tasks"]
            totals["structure_exact_before_classification"] += [tuple(row["source_span"]) for row in structure] == expected_spans
            totals["forward_batches"] += plan.get("timing", {}).get("forward_batches", 0)
            if layout == "prose_full":
                candidates = comma_candidates(current) or ()
                present = len(set(expected_spans) & {candidate.span for candidate in candidates})
                totals["gold_spans_in_punctuation_candidates"] += present
                totals["all_gold_spans_in_punctuation_candidates"] += present == scenario.size
            covered = [tuple(row["source_span"]) for row in selected] == expected_spans
            if body["action"] == "unsupported":
                totals[f"unsupported_{plan.get('reason', 'unspecified')}"] += 1
            elif not plan:
                totals["accepted_as_single"] += 1
                totals["accepted_as_single_retrieve"] += body["action"] == "retrieve"
            if covered:
                if [row["text"] for row in selected] != list(reference):
                    raise ValueError("Selected spans do not yield the reference task text")
                totals["coverage"] += 1
                totals.update(dispatch(plan, reference))
            raw = [row["model_choice"] for row in selected] if covered else []
            actions = [row["action"] for row in selected] if covered else []
            measure(totals, scenario, raw, actions)
        projected = []
        for index, task in enumerate(scenario.tasks):
            state = [turn(scenario.evidence), turn(task.text)] if index == 0 else [turn(task.text)]
            key = digest(state)
            if key not in projection_cache:
                projection_cache[key], _ = request(client, state)
            projected.append(projection_cache[key])
        for name, raw, actions in (
            ("reference_projection", [row["model_choice"] for row in projected], [row["action"] for row in projected]),
            ("reference_actions", [task.label for task in scenario.tasks], [task.label for task in scenario.tasks]),
        ):
            totals = stats[name][scenario.size]
            totals["coverage"] += 1
            totals.update(dispatch(replay_plan(scenario.tasks, actions), reference))
            measure(totals, scenario, raw, actions)
    latency = [{"layout": layout, "bucket": size, "calls": len(samples),
                "warm_p95_ms": round(sorted(samples)[(95 * len(samples) + 99) // 100 - 1], 2)}
               for (layout, size), samples in timings.items()]
    return stats, latency, len(projection_cache)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    scenarios = list(cases())
    tokenizer = AutoTokenizer.from_pretrained(args.model / "tokenizer", local_files_only=True)
    config = json.loads((args.model / "rl_agent_config.json").read_text())
    began = perf_counter()
    with TestClient(create_app(args.model, args.device, long_task=True)) as client:
        startup_ms = (perf_counter() - began) * 1000
        if client.get("/health").json() != {"ready": True, "device": args.device}:
            raise ValueError("The local router did not start on the requested device")
        _, first_ms = request(client, [turn("把原句「沙盒启动成功」改写得简短一些")])
        stats, latency, reference_calls = run(client, scenarios, tokenizer, config["max_len"])
    if any(result["handling_correct"] != result["requests"] for result in stats["reference_actions"].values()):
        raise ValueError("Reference actions failed offline execution fixtures")
    report = {
        "scope": "synthetic development; actual checkpoint and in-process HTTP; backend callbacks are synthetic",
        "device": args.device, "precision": "fp32",
        "artifacts_sha256": {name: sha(args.model / name) for name in
                             ("model.safetensors", "schema.json", "policy.json", "rl_agent_config.json")},
        "synthetic_families": len(FAMILIES), "panel_sha256": digest([asdict(case) for case in scenarios]),
        "requests": len(scenarios), "subtasks": sum(case.size for case in scenarios),
        "cold_startup_ms": round(startup_ms, 2), "cold_first_route_ms": round(first_ms, 2),
        "warm_serial_in_process_api": latency, "reference_projection_unique_calls": reference_calls,
        "results": stats,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
