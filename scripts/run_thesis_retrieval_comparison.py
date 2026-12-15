"""Compare fixed retrieval strategies while reusing every saved router action."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys
import time

from enterprise_router.protocol import cluster_bootstrap_interval, nearest_rank_percentile
from enterprise_router.retrieval_strategies import STRATEGIES as METHODS
from enterprise_router.thesis_evidence import install_reserved_input_guard, refresh_manifest, replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_thesis_rag_evaluation import _write_jsonl, evaluate_arm
from validate_cached_semantic_encoder import load_cached_model

ARMS = ("always_retrieve", "always_skip", "oracle", "run3", "structure", "unfreeze")


def load_saved_actions(path, requests=None):
    path = Path(path)
    actions = {}
    for arm in ARMS:
        target = path / f"{arm}.jsonl"
        if not target.is_file():
            raise ValueError(f"{arm}: missing saved action rows")
        rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
        if len(rows) != 192:
            raise ValueError(f"{arm}: expected 192 saved action rows")
        ids = [row["id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{arm}: Duplicate request id")
        if requests is not None and ids != [row["id"] for row in requests]:
            raise ValueError(f"{arm}: saved action ID order differs from requests")
        actions[arm] = [row["predicted_action"] for row in rows]
    return actions


def _family_effect(baseline, candidate):
    families = defaultdict(lambda: {"delta": 0, "count": 0})
    baseline_by_id = {row["id"]: row for row in baseline}
    for row in candidate:
        before = baseline_by_id[row["id"]]
        if row["gold_action"] != "retrieve" or row["predicted_action"] != "retrieve":
            continue
        family = families[row["scenario_family_id"]]
        before_hit = bool(set(before["evidence_document_ids"][:3]) & set(before.get("required_document_ids") or before["evidence_document_ids"]))
        after_hit = bool(set(row["evidence_document_ids"][:3]) & set(row.get("required_document_ids") or row["evidence_document_ids"]))
        family["delta"] += int(after_hit) - int(before_hit)
        family["count"] += 1
    rows = [{"scenario_family_id": family, **values} for family, values in families.items()]
    return cluster_bootstrap_interval(
        rows, numerator_key="delta", denominator_key="count", bounded=False)


def iter_method_arms(methods):
    for method, method_payload in methods.items():
        for arm, payload in method_payload["arms"].items():
            yield method, arm, payload


def metrics_only(methods):
    result = {method: {"arms": {}} for method in methods}
    for method, arm, payload in iter_method_arms(methods):
        result[method]["arms"][arm] = {"metrics": payload["metrics"]}
    return result


def summarize_methods(result):
    baseline = result["methods"]["dense"]["arms"]["oracle"]["details"]
    summary = {}
    for method, payload in result["methods"].items():
        summary[method] = {
            "oracle_recall3_delta_vs_dense": _family_effect(
                baseline, payload["arms"]["oracle"]["details"]),
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data-thesis-rag")
    parser.add_argument("--actions-dir", type=Path, required=True)
    parser.add_argument("--semantic-model", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    blocked = install_reserved_input_guard()
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    documents = [json.loads(line) for line in (args.data_dir / "documents.jsonl").read_text().splitlines()]
    requests = [json.loads(line) for line in (args.data_dir / "evaluation.jsonl").read_text().splitlines()]
    actions_by_arm = load_saved_actions(args.actions_dir, requests)
    request_ids = {row["id"] for row in requests}
    if len(request_ids) != len(requests):
        raise ValueError("Duplicate request id in RAG evaluation")
    model, tokenizer, model_sha, _ = load_cached_model(args.semantic_model, args.device)
    methods = {}
    for method in METHODS:
        arms = {}
        for arm, actions in actions_by_arm.items():
            evidence_by_id = {}
            retrieval_seconds = {}
            for request, action in zip(requests, actions, strict=True):
                if action == "retrieve":
                    query = "\n".join(turn["content"] for turn in request["state"])
                    started = time.perf_counter()
                    evidence_by_id[request["id"]] = __import__(
                        "enterprise_router.retrieval_strategies", fromlist=["retrieve_with_strategy"]
                    ).retrieve_with_strategy(query, documents, model, tokenizer, strategy=method)
                    retrieval_seconds[request["id"]] = time.perf_counter() - started
                else:
                    evidence_by_id[request["id"]] = []
            metrics, details = evaluate_arm(requests, actions, evidence_by_id)
            for detail in details:
                request = next(row for row in requests if row["id"] == detail["id"])
                detail["required_document_ids"] = request["evidence_document_ids"]
            metrics["routing_seconds_total"] = 0.0
            metrics["retrieval_seconds_total"] = sum(retrieval_seconds.values())
            metrics["retrieval_p95_ms"] = (nearest_rank_percentile(list(retrieval_seconds.values()), .95) * 1000
                                          if retrieval_seconds else None)
            arms[arm] = {"metrics": metrics, "details": details}
        methods[method] = {"arms": arms}
    if methods["dense"]["arms"]["oracle"]["metrics"]["retrieval_recall_at_3"] != 2 / 64:
        raise RuntimeError("Dense baseline no longer reproduces the frozen 2/64 recall")
    summary = summarize_methods({"methods": methods})
    result = {
        "status": "completed",
        "methods": metrics_only(methods),
        "summary": summary,
        "generator_type": "deterministic_evidence_renderer",
        "blocked_file_accesses": blocked,
        "human_review": "pending_human",
        "test_used": False,
    }
    protocol = {
        "experiment": "RETRIEVAL-PAIRED-V1",
        "methods": METHODS,
        "actions_source": str(args.actions_dir),
        "router_inference": "reused_saved_actions",
        "rrf": {"constant": 60, "dense_weight": 1, "lexical_weight": 1},
        "device": args.device,
        "precision": "fp32",
        "text2vec_sha256": model_sha,
        "requests": len(requests),
        "documents": len(documents),
        "generator_type": "deterministic_evidence_renderer",
        "test_used": False,
    }
    effect = summary["hybrid"]["oracle_recall3_delta_vs_dense"]
    conclusion = {
        "summary": (
            f"四方法六臂配对完成；oracle dense Recall@3 为 {methods['dense']['arms']['oracle']['metrics']['retrieval_recall_at_3']:.4f}，"
            f"hybrid 为 {methods['hybrid']['arms']['oracle']['metrics']['retrieval_recall_at_3']:.4f}；"
            f"hybrid-dense 家族效应 {effect['estimate']:.4f}，95% 区间 [{effect['lower']:.4f}, {effect['upper']:.4f}]。"
        ),
        "evidence_scope": "192 条既有虚构请求、96 篇文档、六臂既有路由动作和四种固定检索策略；未重新训练或读取测试。",
        "decision": "保留全部方法及逐请求结果，依据 Recall、答案、失效引用和时延决定后续检索方向，不用 oracle 代替可部署路由。",
        "limitations": "现有检索请求均含合成对象标识，不能据此证明无 ID 或真实企业文本收益；确定性渲染不代表开放生成质量。",
    }
    command = (
        f"PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
        f"scripts/run_thesis_retrieval_comparison.py --data-dir {args.data_dir} "
        f"--actions-dir {args.actions_dir} --semantic-model {args.semantic_model} "
        f"--device {args.device} --output {replay_output(output)}"
    )
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    runs = output / "runs"
    runs.mkdir()
    for method, arm, payload in iter_method_arms(methods):
        _write_jsonl(runs / f"{method}-{arm}.jsonl", payload["details"])
    refresh_manifest(output)
    del model
    gc.collect()
    print(json.dumps({"output": str(output), "hybrid_effect": effect}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
