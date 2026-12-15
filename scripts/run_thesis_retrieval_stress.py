"""Evaluate frozen no-ID and misleading-ID retrieval stress scenarios."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.retrieval_strategies import STRATEGIES as METHODS, retrieve_with_strategy
from enterprise_router.thesis_evidence import install_reserved_input_guard, refresh_manifest, replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_thesis_rag_evaluation import SNAPSHOT, _write_jsonl, evaluate_arm
from validate_cached_semantic_encoder import load_cached_model


def stress_scope_label(requests):
    return "/".join(sorted({row["stress_type"] for row in requests}))


def summarize_stress(methods):
    summary = {}
    for method, payload in methods.items():
        by_type = {}
        for stress_type in sorted({row["stress_type"] for row in payload["details"]}):
            rows = [row for row in payload["details"] if row["stress_type"] == stress_type]
            by_type[stress_type] = {
                "requests": len(rows),
                "retrieval_recall_at_1": sum(bool(set(row["required_document_ids"]) & set(row["evidence_document_ids"][:1]))
                                             for row in rows) / len(rows),
                "retrieval_recall_at_3": sum(bool(set(row["required_document_ids"]) & set(row["evidence_document_ids"][:3]))
                                             for row in rows) / len(rows),
                "answer_correct_rate": sum(row["answer_correct"] for row in rows) / len(rows),
                "unsupported_answer_rate": sum(row["status"] == "completed" and row["citation_supported"] is not True
                                                for row in rows) / len(rows),
            }
        summary[method] = {"by_stress_type": by_type}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--semantic-model", type=Path, default=SNAPSHOT)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    blocked = install_reserved_input_guard()
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Stress data changed after freezing: {name}")
    documents = [json.loads(line) for line in (args.data_dir / "documents.jsonl").read_text().splitlines()]
    requests = [json.loads(line) for line in (args.data_dir / "evaluation.jsonl").read_text().splitlines()]
    request_by_id = {row["id"]: row for row in requests}
    model, tokenizer, model_sha, _ = load_cached_model(args.semantic_model, args.device)
    methods = {}
    for method in METHODS:
        evidence_by_id = {}
        elapsed = []
        for request in requests:
            query = "\n".join(turn["content"] for turn in request["state"])
            started = time.perf_counter()
            evidence_by_id[request["id"]] = retrieve_with_strategy(
                query, documents, model, tokenizer, strategy=method)
            elapsed.append(time.perf_counter() - started)
        metrics, details = evaluate_arm(requests, ["retrieve"] * len(requests), evidence_by_id)
        for row in details:
            row["stress_type"] = request_by_id[row["id"]]["stress_type"]
            row["required_document_ids"] = request_by_id[row["id"]]["evidence_document_ids"]
        metrics["retrieval_seconds_total"] = sum(elapsed)
        metrics["retrieval_p95_ms"] = nearest_rank_percentile(elapsed, .95) * 1000
        methods[method] = {"metrics": metrics, "details": details}
    summary = summarize_stress(methods)
    result = {
        "status": "completed",
        "methods": {method: {"metrics": payload["metrics"]} for method, payload in methods.items()},
        "summary": summary,
        "generator_type": "deterministic_evidence_renderer",
        "blocked_file_accesses": blocked,
        "human_review": "pending_human",
        "test_used": False,
    }
    protocol = {
        "experiment": output.name,
        "data_manifest_sha256": hashlib.sha256((args.data_dir / "manifest.json").read_bytes()).hexdigest(),
        "stress_types": stress_scope_label(requests),
        "methods": METHODS,
        "rrf": {"constant": 60, "dense_weight": 1, "lexical_weight": 1},
        "requests": len(requests),
        "documents": len(documents),
        "device": args.device,
        "precision": "fp32",
        "text2vec_sha256": model_sha,
        "generator_type": "deterministic_evidence_renderer",
        "test_used": False,
    }
    conclusion = {
        "summary": f"四种检索策略已在冻结的 {stress_scope_label(requests)} 场景上完成全量评分，分层结果均已保存。",
        "evidence_scope": f"{len(requests)} 个独立合成 retrieve 请求、{len(documents)} 篇近重复文档；评分前哈希校验通过。",
        "decision": "按分层 Recall、答案正确率和失效证据结果判断条件性收益，不用含 ID 子集结果替代一般能力。",
        "limitations": "样本量较小且均为合成 pending_human；没有真实企业文本、开放式生成或最终独立测试证据。",
    }
    command = (
        f"PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
        f"scripts/run_thesis_retrieval_stress.py --data-dir {args.data_dir} "
        f"--semantic-model {args.semantic_model} --device {args.device} --output {replay_output(output)}"
    )
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    runs = output / "runs"
    runs.mkdir()
    for method, payload in methods.items():
        _write_jsonl(runs / f"{method}.jsonl", payload["details"])
    refresh_manifest(output)
    print(json.dumps({"output": str(output), "summary": summary}))


if __name__ == "__main__":
    raise SystemExit(main())
