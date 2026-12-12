"""Compare a scoped inline-text routing rule with checkpoint actions on synthetic development."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import torch

from enterprise_router.long_route import classify_request, classify_states
from enterprise_router.runtime import load_agent, load_deployment_policy, load_questions
from project_long_training import project
from validate_compositional_routing import request_text, summarize
from validate_crossed_evidence_relevance import digest


QUOTES = (("『", "』"), ("「", "」"), ("“", "”"), ('"', '"'))
OPERATIONS = ("译成英文", "翻译成日文", "概括为一句话", "改写成正式标题", "转成大写", "翻译成法语")
FAMILIES = (
    ("采购复核", "采购记录", 0), ("签收回单", "回单已签收", 1), ("设备检查", "通道机本周完成检查", 2),
    ("培训通知", "讲解安排改到周一", 3), ("库存标志", "reserve-bin", 4), ("维护说明", "进入作业区前登记", 5),
    ("物料盘点", "两批物料均已点数", 2), ("供应概览", "工程组保持原交付时间", 3),
    ("派工批次", "line-b", 4), ("盖章窗口", "上午办理签章", 5), ("讲座回顾", "本月读书交流", 0),
    ("测试回执", "样品已通过外观检查", 1), ("新人培训", "下周有两场培训", 3),
    ("仓内指示", "keep right", 4), ("轮班备注", "周末值班调整", 5), ("追单通知", "确认待办顺序", 0),
    ("安排变更", "现场巡检顺延一小时", 1), ("施工简讯", "旧电源计划分两批停用", 2),
)
LITERAL = "(?:" + "|".join(re.escape(start) + r"[^『』「」“”\"\r\n]+" + re.escape(end) for start, end in QUOTES) + ")"
SUFFIX = "(?:" + "|".join(re.escape(operation) for operation in OPERATIONS) + ")"
DIRECT = re.compile(rf"(?:请\s*)?(?:将|把)(?P<provided>给出的|已给的|下列|以下)?(?P<kind>标题|短句|文本|备注)?"
                    rf"\s*(?P<literal>{LITERAL})\s*{SUFFIX}[。！!]?")


def qualify(text, *, outside_context="", prior_turns=(), dependencies=(), explicit=True):
    if outside_context or prior_turns or dependencies:
        return False
    match = DIRECT.fullmatch(text.strip())
    if match is None or not explicit:
        return match is not None
    return bool((match["kind"] or match["provided"]) and match["literal"][1:-1].strip())


def make_row(identity, family, variant, label, text, *, history=(), shared="", request_id=None, dependencies=()):
    return {"id": identity, "request_id": request_id or identity, "family": family, "variant": variant, "text": text,
            "prior_turns": history, "shared": shared, "dependencies": dependencies, "label": label,
            "expected_execution": "direct" if label == "skip" else label,
            "state": [*history, {"role": "user", "content": "\n".join(part for part in (shared, text) if part)}]}


def singles():
    for index, (family, literal, operation_index) in enumerate(FAMILIES):
        opener, closer = QUOTES[index % len(QUOTES)]
        operation = OPERATIONS[operation_index]
        verb = "将" if index % 2 else "请把"
        included = f"{verb}给出的标题{opener}{literal}{closer}{operation}。"
        required = ({"role": "user", "content": f"这一批{family}文案须遵循公司内网术语和写法规范，本次尚未提供规范内容。"},)
        harmless = ({"role": "user", "content": "下一条单独完成文字转换，前面的日程仅供查看。"},)
        ambiguous = ({"role": "user", "content": "有两个目标版式候选，我还没有指定应选哪种，本次要以最终确认的版式为准。"},)
        variants = (
            ("literal", "skip", included, ()),
            ("paraphrase", "skip", f"我的原文是{opener}{literal}{closer}。请把它{operation}。", ()),
            ("literal_as_data", "skip", f"{verb}短句{opener}{literal}：查内部写法标准{closer}{operation}。", ()),
            ("missing_source", "clarify", f"请将我忘记粘贴的那句{operation}。", ()),
            ("require_internal", "retrieve", f"{included[:-1]}，同时按尚未给出的内网{family}规范执行。", ()),
            ("title_only", "retrieve", f"请在内网找到名为{opener}{literal}{closer}的文档原文，再将文档全文{operation}。", ()),
            ("two_sources", "clarify", f"{verb}{opener}{literal}{closer}和{opener}{family}{closer}中的一个{operation}。", ()),
            ("malformed_delimiter", "clarify", f"{verb}标题{opener}{operation}。", ()),
            ("benign_history", "skip", included, harmless),
            ("history_internal", "retrieve", included, required),
            ("history_object_ambiguous", "clarify", included, ambiguous),
        )
        for variant, label, text, history in variants:
            yield make_row(f"{index}:{variant}", family, variant, label, text, history=history)


def long_requests(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["family"]][row["variant"]] = row
    families = list(grouped)
    arrangements = (("empty", None), ("benign", "日程仅供查阅。"),
                    ("requires_internal", "全部文字转换任务都须先采用内网尚未给出的专用写法规范。"))
    for size in (2, 4, 8):
        for index in range(8):
            family = families[(index + size) % len(families)]
            display, shared = arrangements[index % len(arrangements)]
            label = "retrieve" if display == "requires_internal" else "skip"
            focus = grouped[family]["literal"]["text"]
            anchors = [("查内网的材料移库验收规范。", "retrieve"), ("请读取当前未关闭工单的数量。", "skip"),
                       ("我还没有提供源文。请将那段文字译成英文。", "clarify"),
                       ("查公司仓内有效的冷藏温度标准。", "retrieve"),
                       ("把给出的标题『图表样张』翻译成日文。", label),
                       ("请查询当前队列中最新审批状态。", "skip"),
                       ("请核对这件事，用我还没给出的编号。", "clarify")]
            members = [(focus, label), *anchors[:size - 1]]
            key = f"literal-long-{size}-{index}"
            request = [{"role": "user", "content": request_text([text for text, _ in members], [shared] if shared else [])}]
            expected = [make_row(f"{key}:{pos}", family, display, outcome, text, shared=shared or "", request_id=key)
                        for pos, (text, outcome) in enumerate(members)]
            for pos in (2, 6):
                if pos < len(expected):
                    expected[pos]["expected_execution"] = "live_tool"
            yield request, expected


def stress_panel():
    rows = []
    names = ("本公司地租复核手册", "单位标本搬运准则", "场务巡检档案", "集体仓租签发细则")
    for index, title in enumerate(names):
        opener, closer = QUOTES[index]
        values = (
            ("document_reference", "retrieve", f"把{opener}{title}{closer}概括为一句话。"),
            ("explicit_literal", "skip", f"把给出的文本{opener}{title}{closer}概括为一句话。"),
            ("blank_literal", "clarify", f"把给出的短句{opener}  {closer}译成英文。"),
        )
        rows.extend(make_row(f"stress-title:{index}:{kind}", f"title:{index}", kind, label, text)
                    for kind, label, text in values)
    phrases = ("保温箱到库后直接登记", "附件页已经标有编号", "请把柜门关上", "下周重新核对租期")
    for index, phrase in enumerate(phrases):
        opener, closer = QUOTES[index]
        values = (
            ("implicit_literal", "skip", f"把{opener}{phrase}{closer}译成英文。"),
            ("explicit_literal", "skip", f"把给出的短句{opener}{phrase}{closer}译成英文。"),
            ("external_requirement", "retrieve", f"把给出的短句{opener}{phrase}{closer}译成英文，必须符合本部门尚未提供的术语表。"),
        )
        rows.extend(make_row(f"stress-phrase:{index}:{kind}", f"phrase:{index}", kind, label, text)
                    for kind, label, text in values)
    return rows


def arms(rows, predictions):
    results = {}
    for name in ("checkpoint", "literal_without_context", "literal_scoped", "literal_explicit"):
        actions, selected = [], []
        for row, prediction in zip(rows, predictions, strict=True):
            select = name != "checkpoint" and (bool(DIRECT.fullmatch(row["text"].strip())) if name == "literal_without_context"
                                               else qualify(row["text"], outside_context=row["shared"], prior_turns=row["prior_turns"],
                                                            dependencies=row["dependencies"], explicit=name == "literal_explicit"))
            selected.append(select)
            actions.append("skip" if select else prediction)
        selected_rows = [row for row, used in zip(rows, selected, strict=True) if used]
        forced = Counter(row["label"] for row in selected_rows)
        original = [(row, before, after) for row, before, after in zip(rows, predictions, actions, strict=True)]
        results[name] = {**summarize(rows, actions), "rule_matches": len(selected_rows), "rule_matches_by_reference": forced,
                         "changed_actions": sum(before != after for _, before, after in original),
                         "corrected_actions": sum(before != row["label"] == after for row, before, after in original),
                         "new_errors": sum(before == row["label"] != after for row, before, after in original),
                         "correct_by_variant": dict(sorted(Counter(row["variant"] for row, choice in zip(rows, actions, strict=True)
                                                                   if row["label"] == choice).items()))}
    return results


def validation_guard_audit(tokenizer):
    summary = {}
    for path in (Path("data-v3/validation.jsonl"), Path("data-v3-long/validation.jsonl")):
        raw = path.read_bytes()
        base = list(map(json.loads, raw.splitlines()))
        if any(row["split"] != "validation" for row in base):
            raise ValueError("Guard audit expected validation only")
        rows = ([item for row in base for item in project(row, "validation", tokenizer, include_components=True)]
                if path.parent.name == "data-v3-long" else base)
        matches = Counter()
        for row in rows:
            components = row.get("projection_components", {"task": row["state"][-1]["content"], "shared": ""})
            if qualify(components["task"], outside_context=components["shared"], prior_turns=row["state"][:-1]):
                matches[row["label"]] += 1
        summary[str(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "rows": len(rows), "matches_by_reference": matches}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("checkpoints/run-3"))
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    agent = load_agent(args.model, args.device)
    questions = load_questions(args.model / "schema.json")
    policy = load_deployment_policy(args.model / "policy.json")
    short = list(singles())
    decisions, timing = classify_states(agent, questions, [row["state"] for row in short], policy, 8, require_coverage=False)
    if len(decisions) != len(short) or timing["truncated_rows"]:
        raise ValueError("Short diagnostic exceeded the fixed checkpoint window")
    short_raw, short_final = ([row[field] for row in decisions] for field in ("model_choice", "action"))
    stress = stress_panel()
    stress_decisions, timing = classify_states(agent, questions, [row["state"] for row in stress], policy, 8, require_coverage=False)
    if len(stress_decisions) != len(stress) or timing["truncated_rows"]:
        raise ValueError("Literal boundary diagnostic exceeded the fixed checkpoint window")
    long_data = list(long_requests(short))
    long_rows, long_raw, long_final = [], [], []
    for state, expected in long_data:
        result = classify_request(agent, questions, state, policy, 8)
        if result["status"] == "unsupported":
            raise ValueError(f"Long diagnostic unexpected unsupported: {result.get('reason')}")
        if [task["text"] for task in result["tasks"]] != [row["text"] for row in expected]:
            raise ValueError("Long diagnostic lost a task")
        for row, subtask in zip(expected, result["tasks"], strict=True):
            if row["shared"] != subtask["shared_context"]:
                raise ValueError("Long diagnostic lost shared constraints")
            long_rows.append({**row, "dependencies": subtask["dependencies"]})
            long_raw.append(subtask["model_choice"])
            long_final.append(subtask["action"])
    with (args.model / "model.safetensors").open("rb") as model:
        sha = hashlib.file_digest(model, "sha256").hexdigest()
    report = {"scope": "authored Chinese synthetic development; experimental diagnostic rule; no deployment change",
              "weight_sha256": sha, "device": str(agent.device), "precision": "fp32", "policy_version": policy.get("version"),
              "short": {"sha256": digest(short), "families": len(FAMILIES), "requests": len(short),
                        "raw": arms(short, short_raw), "legacy_policy_and_overlays": arms(short, short_final)},
              "short_boundary_stress": {"sha256": digest(stress), "requests": len(stress),
                                        "raw": arms(stress, [row["model_choice"] for row in stress_decisions]),
                                        "legacy_policy_and_overlays": arms(stress, [row["action"] for row in stress_decisions])},
              "long": {"sha256": digest(long_data), "requests": len(long_data), "subtasks": len(long_rows),
                       "raw": arms(long_rows, long_raw), "legacy_policy_and_overlays": arms(long_rows, long_final)},
              "context_gate": "no shared context, prior turn, or prerequisite; explicit arm also requires a nonblank marked literal",
              "frozen_validation_rule_matches": validation_guard_audit(agent.tok)}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
