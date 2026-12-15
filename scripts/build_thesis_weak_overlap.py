"""Freeze weak-lexical-overlap paraphrase and decoy scenarios before scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.retrieval_weak_overlap_data import build_weak_overlap_benchmark
from enterprise_router.thesis_evidence import replay_output, write_experiment


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence", type=Path, default=Path("reports/thesis-experiments/WEAK-OVERLAP-DATA-V1"))
    parser.add_argument("--cross-answer-language", choices=("english", "chinese"), default="english")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    evidence = args.evidence.resolve()
    if output.exists() or evidence.exists():
        parser.error("Expected new data and evidence directories")
    documents, requests = build_weak_overlap_benchmark(
        cross_answer_in_english=args.cross_answer_language == "english", version=args.version)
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
    manifest = {
        "dataset": f"weak-lexical-overlap-{args.version}",
        "cross_answer_language": args.cross_answer_language,
        "synthetic": True,
        "documents": len(documents),
        "requests": len(requests),
        "families": len(families),
        "stress_types": {name: sum(row["stress_type"] == name for row in requests)
                         for name in sorted({row["stress_type"] for row in requests})},
        "human_review": "pending_human",
        "sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                   for name in ("documents.jsonl", "evaluation.jsonl", "annotation-review.jsonl")},
    }
    _write_json(output / "manifest.json", manifest)
    protocol = {"experiment": f"WEAK-OVERLAP-DATA-{args.version.upper()}", "scoring_started": False,
                "documents": len(documents), "requests": len(requests), "test_used": False}
    result = {"status": "completed", **manifest, "test_used": False}
    conclusion = {
        "summary": f"评分前冻结 {len(families)} 个弱词面重合家族、{len(documents)} 篇文档；中文释义、英中跨语言和误导性近邻均完整保留。",
        "evidence_scope": "独立 AI 合成的弱词面重合检索数据与构建审计，尚未进行模型评分。",
        "decision": "允许按既有四种固定策略评分，不因结果修改查询、文档或样本构成。",
        "limitations": "样本仍为合成且 pending_human，不代表真实企业语义分布、人工验收或最终独立测试。",
    }
    command = (f"PYTHONPATH=src .venv/bin/python scripts/build_thesis_weak_overlap.py "
               f"--output {replay_output(output)} --evidence {replay_output(evidence)} "
               f"--cross-answer-language {args.cross_answer_language} --version {args.version}")
    write_experiment(evidence.parent, evidence.name, protocol, result, conclusion, command)
    print(json.dumps({"output": str(output), "evidence": str(evidence), "requests": len(requests)}))


if __name__ == "__main__":
    main()
