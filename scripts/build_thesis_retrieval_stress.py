"""Freeze the independent retrieval stress benchmark before any model scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.retrieval_stress_data import build_stress_benchmark
from enterprise_router.thesis_evidence import replay_output, write_experiment


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence", type=Path, default=Path("reports/thesis-experiments/RETRIEVAL-STRESS-DATA-V1"))
    args = parser.parse_args(argv)
    output = args.output.resolve()
    evidence = args.evidence.resolve()
    if output.exists() or evidence.exists():
        parser.error("Expected new data and evidence directories")
    documents, requests = build_stress_benchmark()
    output.mkdir(parents=True)
    for name, rows in (("documents.jsonl", documents), ("evaluation.jsonl", requests)):
        with (output / name).open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    families = sorted({row["scenario_family_id"] for row in requests})
    with (output / "annotation-review.jsonl").open("w", encoding="utf-8") as stream:
        for family in families:
            stream.write(json.dumps({"scenario_family_id": family, "review_status": "pending_human",
                                     "reviewer": None, "reviewed_at": None}) + "\n")
    hashes = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
              for name in ("documents.jsonl", "evaluation.jsonl", "annotation-review.jsonl")}
    manifest = {
        "dataset": "independent-retrieval-stress-v1",
        "synthetic": True,
        "documents": len(documents),
        "requests": len(requests),
        "families": len(families),
        "stress_types": {name: sum(row["stress_type"] == name for row in requests)
                         for name in sorted({row["stress_type"] for row in requests})},
        "human_review": "pending_human",
        "sha256": hashes,
    }
    _write_json(output / "manifest.json", manifest)
    protocol = {"experiment": "RETRIEVAL-STRESS-DATA-V1", "scoring_started": False,
                "documents": len(documents), "requests": len(requests), "test_used": False}
    result = {"status": "completed", **manifest, "test_used": False}
    conclusion = {
        "summary": f"评分前冻结 {len(families)} 个检索压力家族、{len(documents)} 篇文档；无 ID、误导 ID 和英文无 ID 均完整保留。",
        "evidence_scope": "独立 AI 合成检索压力数据与确定性构建审计，尚未进行模型评分。",
        "decision": "允许按冻结的四种检索策略评分，不根据结果删改样本。",
        "limitations": "所有场景仍为合成数据且 pending_human，不代表真实企业文档分布或人工语义验收。",
    }
    command = (
        f"PYTHONPATH=src .venv/bin/python scripts/build_thesis_retrieval_stress.py "
        f"--output {replay_output(output)} --evidence {replay_output(evidence)}"
    )
    write_experiment(evidence.parent, evidence.name, protocol, result, conclusion, command)
    print(json.dumps({"output": str(output), "evidence": str(evidence), "requests": len(requests)}))


if __name__ == "__main__":
    main()
