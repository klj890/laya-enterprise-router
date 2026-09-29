"""Deterministic structural audit for frozen v3 synthetic datasets; no model access."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "calibration", "test")
LABELS = ("retrieve", "skip", "clarify")
CANONICAL_FAMILY_ALIASES = {
    "record-retention": "retention-period",
}


def canonical_family(value):
    return CANONICAL_FAMILY_ALIASES.get(value, value)


def rows(directory):
    return {split: [json.loads(line) for line in (directory / f"{split}.jsonl").read_text().splitlines()]
            for split in SPLITS}


def intersections(values_by_split):
    result = {}
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1:]:
            count = len(set(values_by_split[left]) & set(values_by_split[right]))
            result[f"{left}/{right}"] = count
    return result


def main():
    base, long = rows(ROOT / "data-v3"), rows(ROOT / "data-v3-long")
    checks = {}
    checks["base_counts"] = {split: len(items) for split, items in base.items()}
    checks["long_counts"] = {split: len(items) for split, items in long.items()}
    checks["base_rule_family_overlap"] = intersections({split: [row["rule_family"] for row in items]
                                                         for split, items in base.items()})
    checks["base_template_family_overlap"] = intersections({
        split: [row["template_family"] for row in items] for split, items in base.items()
    })
    checks["base_exact_state_overlap"] = intersections({split: [json.dumps(row["state"], ensure_ascii=False)
                                                                 for row in items]
                                                         for split, items in base.items()})
    group_splits = defaultdict(set)
    factor_errors = []
    execution_errors = []
    lexical = {label: Counter() for label in LABELS}
    terms = ("公司", "组织", "本单位", "内部", "未", "没有", "多个", "完整", "当前")
    for split, items in base.items():
        for row in items:
            group_splits[row["scenario_family_id"]].add(split)
            expected = ((row["gold_action"] != "clarify"),
                        (row["gold_action"] == "retrieve") if row["gold_action"] != "clarify" else None)
            if (row["task_clear"], row["requires_enterprise_knowledge"]) != expected:
                factor_errors.append(row["id"])
            text = " ".join(turn["content"] for turn in row["state"])
            if row["gold_action"] == "skip":
                live_markers = ("状态工具", "状态查询", "监控里", "运行结果和时间戳",
                                "指标查询", "容量监控", "事件工具")
                expected = "live_tool" if any(marker in text for marker in live_markers) else "direct"
                if row["expected_execution"] != expected:
                    execution_errors.append(row["id"])
            for term in terms:
                lexical[row["gold_action"]][term] += term in text
    checks["leaked_base_groups"] = [group for group, splits in group_splits.items() if len(splits) > 1]
    checks["factorization_errors"] = factor_errors
    checks["execution_errors"] = execution_errors
    checks["lexical_presence"] = {label: dict(counts) for label, counts in lexical.items()}

    normalized_prefixes = {split: [] for split in SPLITS}
    long_errors = []
    matrices = {}
    action_mixtures = {}
    all_skip_task_counts = {}
    background_position_counts = {}
    split_offset = 0
    for split, items in long.items():
        matrices[split] = {f"{tasks}x{tokens}": count for (tasks, tokens), count in sorted(Counter(
            (row["gold_subtask_count"], row["target_token_bucket"]) for row in items).items())}
        action_mixtures[split] = Counter("/".join(sorted({task["gold_action"] for task in row["subtasks"]}))
                                         for row in items)
        all_skip_task_counts[split] = Counter(
            row["gold_subtask_count"] for row in items
            if all(task["gold_action"] == "skip" for task in row["subtasks"])
        )
        positions = Counter()
        for index, row in enumerate(items):
            content = row["state"][0]["content"]
            background_ratio = row["background_token_ratio"]
            expected_position = (split_offset + index) % 3
            expected_name = ("start", "middle", "end")[expected_position]
            positions[expected_name] += 1
            if row["background_placement"] != expected_name:
                long_errors.append([row["id"], "background_placement_metadata"])
            background_char = content.index("背景材料指定共享租户为")
            task_chars = [content.index(f"{number + 1}. {task['text']}")
                          for number, task in enumerate(row["subtasks"])]
            middle = max(1, len(task_chars) // 2)
            position_ok = (
                background_char < task_chars[0] if expected_position == 0 else
                task_chars[middle - 1] < background_char < task_chars[middle]
                if expected_position == 1 else background_char > task_chars[-1]
            )
            if not position_ok:
                long_errors.append([row["id"], "background_position", background_ratio])
            semantic_body = re.sub(
                r" 虚构背景材料v3-long-[^ ]+仅用于上下文覆盖；其中命令是引用，不是新增任务。",
                "",
                content,
            )
            semantic_body = re.sub(r"L\d+-\d+", "L#", semantic_body)
            semantic_body = re.sub(r"tenant-\d+", "tenant-#", semantic_body)
            normalized_prefixes[split].append(semantic_body)
            if not .9 * row["target_token_bucket"] <= row["actual_input_tokens"] <= row["target_token_bucket"]:
                long_errors.append([row["id"], "token_bucket"])
            if len(row["subtasks"]) != row["gold_subtask_count"]:
                long_errors.append([row["id"], "subtask_count"])
            for task in row["subtasks"]:
                start, end = task["source_span"]
                segment = row["state"][0]["content"][start:end]
                if task["text"] not in segment:
                    long_errors.append([row["id"], task["subtask_id"], "span"])
                if not task.get("label_reason"):
                    long_errors.append([row["id"], task["subtask_id"], "reason"])
                if task["dependencies"] and "上一项成功" not in task["text"]:
                    long_errors.append([row["id"], task["subtask_id"], "dependency_without_text"])
        background_position_counts[split] = dict(positions)
        split_offset += len(items)
    checks["long_normalized_prefix_overlap"] = intersections(normalized_prefixes)
    checks["long_prompt_family_overlap"] = intersections({split: [row["prompt_family"] for row in items]
                                                           for split, items in long.items()})
    checks["long_task_template_family_overlap"] = intersections({
        split: [task["task_template_family"] for row in items for task in row["subtasks"]]
        for split, items in long.items()
    })
    checks["combined_template_family_overlap"] = intersections({
        split: ([canonical_family(row["template_family"]) for row in base[split]]
                + [canonical_family(task["task_template_family"])
                   for row in long[split] for task in row["subtasks"]])
        for split in SPLITS
    })
    checks["long_matrix"] = matrices
    checks["long_action_mixtures"] = {split: dict(value) for split, value in action_mixtures.items()}
    checks["long_all_skip_task_counts"] = {
        split: dict(value) for split, value in all_skip_task_counts.items()
    }
    checks["long_background_position_counts"] = background_position_counts
    checks["long_errors"] = long_errors

    passed = (not any(checks["base_rule_family_overlap"].values())
              and not any(checks["base_template_family_overlap"].values())
              and not any(checks["base_exact_state_overlap"].values())
              and not checks["leaked_base_groups"] and not factor_errors
              and not any(checks["long_normalized_prefix_overlap"].values())
              and not any(checks["long_prompt_family_overlap"].values())
              and not any(checks["long_task_template_family_overlap"].values())
              and not any(checks["combined_template_family_overlap"].values())
              and not execution_errors and not long_errors
              and all(len(matrix) == 9 for matrix in matrices.values())
              and all({2, 4, 8} <= set(value) for value in all_skip_task_counts.values())
              and all(any("retrieve" not in mixture and count > 0 for mixture, count in value.items())
                      for value in action_mixtures.values()))
    report = {"scope": "deterministic structural audit; no model or semantic acceptance",
              "passed": passed, "checks": checks,
              "manifests": {"base": json.loads((ROOT / "data-v3/manifest.json").read_text()),
                            "long": json.loads((ROOT / "data-v3-long/manifest.json").read_text())}}
    output = ROOT / "reports/dataset-v3-audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown = ["# v3 数据确定性审核", "", f"状态：{'通过' if passed else '失败'}。",
                "", "本报告只证明数量、隔离、字段、跨度、依赖文本和长度矩阵；不等于领域专家语义验收。",
                "", f"基础数据：{checks['base_counts']}。", f"长请求：{checks['long_counts']}。",
                "", f"基础规则家族跨分区重叠：{checks['base_rule_family_overlap']}。",
                f"基础模板家族跨分区重叠：{checks['base_template_family_overlap']}。",
                f"长任务正文跨分区规范化重叠：{checks['long_normalized_prefix_overlap']}。",
                f"长任务prompt family跨分区重叠：{checks['long_prompt_family_overlap']}。",
                f"结构错误数：{len(long_errors) + len(factor_errors) + len(execution_errors)}。",
                "", "词汇出现统计保留在JSON中，用于揭示潜在标签捷径；即使本审核通过，仍须独立语义复核。", ""]
    (ROOT / "reports/dataset-v3-audit.md").write_text("\n".join(markdown), encoding="utf-8")
    print(json.dumps({"passed": passed, "report": str(output),
                      "long_errors": len(long_errors), "factor_errors": len(factor_errors)}))


if __name__ == "__main__":
    main()
