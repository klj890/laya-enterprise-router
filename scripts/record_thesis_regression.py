"""Package a raw isolated development regression as a complete research experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprise_router.thesis_evidence import replay_output, write_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiment-id", default="FINAL-REGRESSION-REPLAY")
    args = parser.parse_args(argv)
    if args.output.name != args.experiment_id:
        parser.error("Output directory name must equal --experiment-id")
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    if not raw.get("successful") or raw.get("failures") or raw.get("errors"):
        raise ValueError("Regression evidence must be successful with no failures or errors")
    if raw.get("blocked_file_accesses"):
        raise ValueError("Regression evidence contains reserved input accesses")
    if not isinstance(raw.get("skipped"), list):
        raise ValueError("Regression skipped field must be a list")
    skipped = len(raw["skipped"])
    result = {
        "status": "completed",
        "ran": raw["ran"],
        "passed": raw["passed"],
        "skipped": skipped,
        "successful": raw["successful"],
        "blocked_file_accesses": raw["blocked_file_accesses"],
        "raw_result": raw,
        "test_used": False,
    }
    conclusion = {
        "summary": (
            f"最终开发回归执行 {raw['ran']} 项，通过 {raw['passed']} 项，跳过 {skipped} 项；"
            "失败和错误为空，保留输入访问为空。"
        ),
        "evidence_scope": "当前工作树的隔离开发回归，排除直接读取保留分区的测试，使用原始 JSON 计数。",
        "decision": "接受当前开发代码与实验协议验证结果；研究模型是否晋级仍由独立校准和测试另行决定。",
        "limitations": "公开基准跳过项见原始记录；回归不代表模型独立验收、人工语义评审或生产准入。",
    }
    protocol = {
        "experiment": args.experiment_id,
        "scope": "isolated development regression",
        "raw_input": str(args.input),
        "test_used": False,
    }
    reproduce = (
        f"PYTHONPATH=src .venv/bin/python scripts/record_thesis_regression.py "
        f"--input {args.input} --output {replay_output(args.output)} "
        f"--experiment-id {replay_output(args.output).name}"
    )
    write_experiment(args.output.parent, args.experiment_id, protocol, result, conclusion, reproduce)
    print(json.dumps({"output": str(args.output), "ran": raw["ran"], "passed": raw["passed"], "skipped": skipped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
