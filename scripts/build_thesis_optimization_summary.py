"""Build the optimization-stage summary exclusively from saved experiment artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_thesis_experiments import _find_key, audit_experiment_tree


def _observation(path):
    text = path.read_text(encoding="utf-8")
    start = text.index("## 观察结果") + len("## 观察结果")
    end = text.index("## 证据范围")
    return text[start:end].strip()


def _is_superseded(experiment):
    exact = {
        "CANDIDATE-SMOKE", "FINAL-REGRESSION", "FINAL-REGRESSION-V2", "FINAL-REGRESSION-V3",
        "PERFORMANCE", "PERFORMANCE-V2",
        "PUBLIC-DIAGNOSTICS", "RAG-E2E", "RAG-E2E-V2", "RAG-E2E-V3", "RAG-LAZY-SMOKE",
        "V4-DATA", "V4-DATA-V2", "V4-STRUCTURE", "V4-STRUCTURE-V2", "V4-UNFREEZE", "V4-UNFREEZE-V2",
    }
    prefixes = ("DEV-CALIBRATION-", "PUBLIC-E1-", "PUBLIC-E2-", "PUBLIC-FROZEN-", "PUBLIC-UNFROZEN-")
    return experiment in exact or (experiment.startswith(prefixes) and not experiment.endswith("-V3"))


def _experiment_row(root, experiment):
    result = json.loads((root / experiment / "result.json").read_text())
    observation = _observation(root / experiment / "conclusion.md").replace("\n", " ")
    return f"| `{experiment}` | {result['status']} | {observation} |"


def render_summary(root):
    root = Path(root)
    audit = audit_experiment_tree(root)
    experiments = sorted(audit["experiments"])
    current = [experiment for experiment in experiments if not _is_superseded(experiment)]
    superseded = [experiment for experiment in experiments if _is_superseded(experiment)]
    lines = [
        "# 企业 RAG 三路路由研究优化阶段总结",
        "",
        "本文件仅汇总优化阶段已保存实验；最终验收、生产准入和真实企业效果需由相应证据另行确认。",
        "",
        "## 当前证据",
        "",
        "| 实验 | 状态 | 已保存观察结果 |",
        "|---|---|---|",
    ]
    lines.extend(_experiment_row(root, experiment) for experiment in current)
    pending = 0
    for experiment in current:
        result = json.loads((root / experiment / "result.json").read_text())
        pending += sum(value for value in _find_key(result, "pending_human") if isinstance(value, int))
    lines.extend([
        "",
        "## 缺陷历史与替代结果",
        "",
        "以下结果保留用于审计研究过程，不得用于当前模型效果结论；替代口径见台账和各 V2/V3 结论。",
        "",
        "| 实验 | 状态 | 历史观察结果 |",
        "|---|---|---|",
    ])
    lines.extend(_experiment_row(root, experiment) for experiment in superseded)
    lines.extend([
        "",
        "## 证据边界",
        "",
        f"- 待人工复核计数（按各实验协议口径）：{pending}，状态为 `pending_human`。",
        "- 短测试在优化阶段保持封存；公开诊断只作为限定能力代理。",
        "- 确定性 RAG 渲染结果不代表开放式 LLM 生成质量。",
        "- 每项实验的详细证据范围、研究决定和限制见各自 `conclusion.md`。",
        "",
        "## 下一轮建议",
        "",
        "优先处理开发验证与公开诊断之间的分布差异、检索漏档、跨种子校准波动及未通过的风险门槛；新实验继续执行相同的测试隔离和结论保存协议。",
        "",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Expected a new summary path")
    args.output.write_text(render_summary(args.root), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}))


if __name__ == "__main__":
    main()
