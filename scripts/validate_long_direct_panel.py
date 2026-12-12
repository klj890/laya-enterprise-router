"""Check authored long-request direct-handling cases outside the frozen v3 fixture set."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from enterprise_router.runtime import load_agent, load_questions
from validate_long_route import run


FIXTURES = (
    (
        ("direct", "把已给出的英文状态“Build succeeded”翻译成中文。"),
        ("live_tool", "查看租户青枫的监控仪表盘，读取当前队列深度。"),
    ),
    (
        ("direct", "本周期共处理 240 份文件，12 份超时，请计算超时比例。"),
        ("clarify", "通知两位负责人之一，但没有附接收人或选择标准，请先确认接收人。"),
    ),
    (
        ("direct", "把给出的工单号 Q8、Q3、Q5 按尾号升序排列。"),
        ("direct", "将已给出的“数据库重启完成，等待校验”压缩成八到十二个字。"),
        ("direct", "已给公司手册原文：连续失败三次才须上报。已知失败两次，请判断是否须上报。"),
        ("direct", "根据附在任务中的条目“周一演练、周三复盘”，提取两个活动名称。"),
    ),
    (
        ("direct", "仅根据已提供的“新账户必须双人复核”，写一条中文提醒。"),
        ("live_tool", "从现在的只读状态面板取租户青枫的活跃连接数。"),
        ("retrieve", "核对未附上的现行内部变更制度，说明紧急变更由哪个组织岗位审批。"),
        ("clarify", "对比一份报表与上期报表，但上期改用财政周期或自然月尚未确认。"),
    ),
    (
        ("direct", "将已给出的金额 27、19、54 相加。"),
        ("direct", "把已给原句“我明天再回复你”改成正式书面语。"),
        ("direct", "把已给出的 90 分钟转换为小时。"),
        ("direct", "从现成条目“Z1 已结束；Z2 等待；Z3 已结束”列出已结束的编号。"),
        ("direct", "将日期 2026 年 4 月 9 日写成 ISO 日期字符串。"),
        ("direct", "已注明内部规则为只接受 PDF；本次文件类型是图片，判断是否接受。"),
        ("direct", "把提供的英文“Please verify the backup”翻译为中文。"),
        ("direct", "仅根据描述“温度由 20 升到 25 度”，写出温度增加的度数。"),
    ),
    (
        ("live_tool", "从租户青枫的当前告警仪表盘读取严重告警的数量。"),
        ("direct", "仅在上一项成功完成后，把提供的“值班已交接”改成一条简短标题。"),
        ("retrieve", "查询未附的公司合同留档准则，说明已终止合同须保留多久。"),
        ("clarify", "拟写邮件给项目联系人，但两个候选联系人都符合描述，请先确认收件人。"),
        ("direct", "把给出的资产码 A12、A02、A09 按字典序排好。"),
        ("live_tool", "在只读作业面板查询租户青枫目前显示的失败任务数。"),
        ("direct", "已给部门算式为实际量除以计划量；实际 48、计划 60，请代入计算。"),
        ("clarify", "为一组简报选择对外语种，但没有指定受众或语言，请先确认语言。"),
    ),
)

GOLD = {"direct": "skip", "live_tool": "skip", "retrieve": "retrieve", "clarify": "clarify"}


def panel(tokenizer):
    rows = []
    for number, fixture in enumerate(FIXTURES, 1):
        prefix = "背景材料指定共享租户为青枫。\n"
        text = prefix
        tasks = []
        for i, (execution, instruction) in enumerate(fixture, 1):
            line = f"{i}. {instruction}"
            tasks.append({
                "subtask_id": f"subtask-{i}", "text": instruction,
                "source_span": [len(text), len(text) + len(line)],
                "dependencies": [f"subtask-{i - 1}"] if instruction.startswith("仅在上一项成功完成后") else [],
                "shared_constraints": [], "gold_action": GOLD[execution], "expected_execution": execution,
            })
            text += line + "\n"
        actions = {task["gold_action"] for task in tasks}
        identity = f"direct-panel-{number}"
        rows.append({"id": identity, "scenario_family_id": identity, "gold_subtask_count": len(tasks),
                     "state": [{"role": "user", "content": text}], "subtasks": tasks,
                     "target_token_bucket": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
                     "summary_action": next(action for action in ("retrieve", "clarify", "skip") if action in actions)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    measurements = []
    for path in args.models:
        agent = load_agent(path, args.device)
        fixtures = panel(agent.tok)
        results = run(agent, load_questions(path / "schema.json"), None, fixtures, 8)
        counts = Counter()
        correct = Counter()
        for gold, record in zip(fixtures, results, strict=True):
            for task, prediction in zip(gold["subtasks"], record["tasks"], strict=True):
                execution = task["expected_execution"]
                counts[execution] += 1
                correct[execution] += task["gold_action"] == prediction["final_action"]
        measurements.append({"model": path.name, "device": str(agent.device), "precision": "fp32",
                             "requests": len(results), "complete": sum(row["complete"] for row in results),
                             "by_execution": {kind: {"correct": correct[kind], "total": count}
                                              for kind, count in sorted(counts.items())},
                             "records": [{key: row[key] for key in ("id", "status", "tasks")} for row in results]})
        del agent
    fixture_bytes = json.dumps(FIXTURES, ensure_ascii=False, separators=(",", ":")).encode()
    report = {"scope": "authored diagnostic cases; not an independently reviewed blind set",
              "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(), "results": measurements}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
