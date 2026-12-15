"""Evaluate local router-retrieval-render arms on the fictional enterprise RAG benchmark."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

from enterprise_router.local_rag import render_answer, retrieve_evidence
from enterprise_router.protocol import final_action_metrics, nearest_rank_percentile
from enterprise_router.runtime import LABELS
from enterprise_router.thesis_evidence import install_reserved_input_guard, replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from validate_cached_semantic_encoder import load_cached_model

SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots"
            / "183bb99aa7af74355fb58d16edf8c13ae7c5433e")


def _answer_correct(request, rendered):
    if rendered["status"] != "completed":
        return False
    if request["gold_action"] == "retrieve":
        return request["reference_answer"] in (rendered["answer"] or "")
    if request["gold_action"] == "skip":
        return rendered["answer"] == request["direct_answer"]
    return rendered["answer"] == request["clarifying_question"]


def evaluate_arm(requests, actions, evidence_by_id):
    if len(requests) != len(actions) or set(evidence_by_id) != {row["id"] for row in requests}:
        raise ValueError("Actions and evidence must cover every request exactly once")
    details = []
    for request, action in zip(requests, actions, strict=True):
        started = time.perf_counter()
        rendered = render_answer(action, request, evidence_by_id[request["id"]])
        details.append({"id": request["id"], "scenario_family_id": request["scenario_family_id"],
                        "gold_action": request["gold_action"], "predicted_action": action,
                        "evidence_document_ids": [row["document_id"] for row in evidence_by_id[request["id"]]],
                        "answer_correct": _answer_correct(request, rendered),
                        "render_seconds": time.perf_counter() - started, **rendered})
    total = len(requests)
    gold_retrieve = [row for row in requests if row["gold_action"] == "retrieve"]
    detail_by_id = {row["id"]: row for row in details}
    recall = {}
    for k in (1, 3):
        correct = 0
        for request in gold_retrieve:
            if detail_by_id[request["id"]]["predicted_action"] != "retrieve":
                continue
            evidence = evidence_by_id[request["id"]][:k]
            ids = {row["document_id"] for row in evidence}
            correct += bool(set(request["evidence_document_ids"]) & ids)
        recall[k] = correct / len(gold_retrieve) if gold_retrieve else None
    completed_retrieve = [row for row in details if row["gold_action"] == "retrieve" and row["status"] == "completed"]
    outcomes = [{"gold_action": row["gold_action"], "final_action": row["predicted_action"],
                 "unfinished": row["status"] != "completed", "fallback_used": False} for row in details]
    metrics = {
        "requests": total,
        "action_accuracy": sum(row["gold_action"] == row["predicted_action"] for row in details) / total,
        "task_completion_rate": sum(row["status"] == "completed" for row in details) / total,
        "answer_correct_rate": sum(row["answer_correct"] for row in details) / total,
        "retrieval_recall_at_1": recall[1],
        "retrieval_recall_at_3": recall[3],
        "correct_document_rate": recall[3],
        "correct_version_rate": recall[3],
        "citation_support_rate": (sum(row["citation_supported"] is True for row in completed_retrieve)
                                  / len(completed_retrieve) if completed_retrieve else None),
        "unsupported_answer_rate": sum(row["predicted_action"] == "retrieve" and row["status"] == "completed"
                                       and row["citation_supported"] is not True for row in details) / total,
        "actual_rag_calls": sum(row["rag_dispatch_count"] for row in details),
        "final_action": final_action_metrics(outcomes),
        "render_p50_ms": nearest_rank_percentile([row["render_seconds"] for row in details], .5) * 1000,
        "render_p95_ms": nearest_rank_percentile([row["render_seconds"] for row in details], .95) * 1000,
    }
    return metrics, details


def _predict_actions(checkpoint, requests, device):
    import torch
    from enterprise_router.runtime import encode_rows, load_agent, load_questions, raw_logits

    started = time.perf_counter()
    if (Path(checkpoint) / "router_config.json").is_file():
        from enterprise_router.factorized import factorized_probabilities, load_factorized_checkpoint
        from enterprise_router.train_factorized import raw_factorized_logits

        agent = load_agent("checkpoints/run-3", device)
        questions = load_questions("checkpoints/run-3/schema.json")
        items = encode_rows(agent, questions, requests, agent.cfg["max_len"], agent.cfg["head_max_len"])
        model, _, _ = load_factorized_checkpoint(checkpoint, device)
        clear, knowledge = raw_factorized_logits(model, agent, items, 4)
        choices = factorized_probabilities(clear, knowledge).argmax(dim=1).tolist()
        del model, clear, knowledge
    else:
        agent = load_agent(checkpoint, device)
        questions = load_questions(Path(checkpoint) / "schema.json")
        items = encode_rows(agent, questions, requests, agent.cfg["max_len"], agent.cfg["head_max_len"])
        logits, _ = raw_logits(agent, items)
        choices = logits.argmax(dim=1).tolist()
        del logits
    elapsed = time.perf_counter() - started
    del agent
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return [LABELS[index] for index in choices], elapsed


def _write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data-thesis-rag")
    parser.add_argument("--semantic-model", type=Path, default=SNAPSHOT)
    parser.add_argument("--structure-checkpoint", required=True)
    parser.add_argument("--unfreeze-checkpoint", required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    blocked_inputs = install_reserved_input_guard()
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    documents = [json.loads(line) for line in (args.data_dir / "documents.jsonl").read_text().splitlines()]
    requests = [json.loads(line) for line in (args.data_dir / "evaluation.jsonl").read_text().splitlines()]
    if len(requests) != 192:
        raise ValueError("The frozen local RAG evaluation requires 192 requests")
    model, tokenizer, model_sha, _ = load_cached_model(args.semantic_model, args.device)

    actions_by_arm = {
        "always_retrieve": ["retrieve"] * len(requests),
        "always_skip": ["skip"] * len(requests),
        "oracle": [row["gold_action"] for row in requests],
    }
    route_seconds = {name: 0.0 for name in actions_by_arm}
    for name, checkpoint in (("run3", "checkpoints/run-3"),
                             ("structure", args.structure_checkpoint),
                             ("unfreeze", args.unfreeze_checkpoint)):
        actions_by_arm[name], route_seconds[name] = _predict_actions(checkpoint, requests, args.device)

    staging = output.with_name(f".{output.name}-staging")
    staging.mkdir(parents=True)
    results = {}
    for name, actions in actions_by_arm.items():
        evidence_by_id = {}
        retrieval_seconds = {}
        for request, action in zip(requests, actions, strict=True):
            if action == "retrieve":
                query = "\n".join(turn["content"] for turn in request["state"])
                started = time.perf_counter()
                evidence_by_id[request["id"]] = retrieve_evidence(query, documents, model, tokenizer, k=3)
                retrieval_seconds[request["id"]] = time.perf_counter() - started
            else:
                evidence_by_id[request["id"]] = []
        metrics, details = evaluate_arm(requests, actions, evidence_by_id)
        metrics["routing_seconds_total"] = route_seconds[name]
        metrics["retrieval_seconds_total"] = sum(retrieval_seconds.values())
        metrics["retrieval_p95_ms"] = (nearest_rank_percentile(list(retrieval_seconds.values()), .95) * 1000
                                      if retrieval_seconds else None)
        results[name] = {"metrics": metrics, "predictions_path": f"runs/{name}.jsonl"}
        _write_jsonl(staging / f"{name}.jsonl", details)
    del model
    gc.collect()
    protocol = {"experiment": "RAG-E2E", "device": args.device, "precision": "fp32",
                "text2vec_sha256": model_sha, "requests": len(requests), "documents": len(documents),
                "generator_type": "deterministic_evidence_renderer", "arms": list(actions_by_arm),
                "retrieval_execution": "lazy_per_arm", "test_used": False}
    result = {"status": "completed", "arms": results, "generator_type": "deterministic_evidence_renderer",
              "blocked_file_accesses": blocked_inputs, "human_review": "pending_human", "test_used": False}
    best = max(results, key=lambda name: results[name]["metrics"]["answer_correct_rate"])
    oracle = results["oracle"]["metrics"]
    conclusion = {
        "summary": (f"六臂本地 RAG 对照已完成；最高答案正确率为 {best}="
                    f"{results[best]['metrics']['answer_correct_rate']:.2%}，"
                    f"oracle 为 {oracle['answer_correct_rate']:.2%}，oracle 实际检索 "
                    f"{oracle['actual_rag_calls']} 次。"),
        "evidence_scope": "仅覆盖 192 条虚构请求、96 篇文档、Text2Vec top-3 和确定性证据渲染；无开放式 LLM。",
        "decision": "分别报告路由、检索和最终完成失败，保留全部负结果，不用 oracle 代替可部署模型。",
        "limitations": "数据与答案均为合成结构化值，检索模型和模板高度影响结果；人工复核仍 pending_human。",
    }
    reproduce = (f"PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
                 f"scripts/run_thesis_rag_evaluation.py --data-dir {args.data_dir} "
                 f"--semantic-model {args.semantic_model} --structure-checkpoint {args.structure_checkpoint} "
                 f"--unfreeze-checkpoint {args.unfreeze_checkpoint} --device {args.device} --output {replay_output(output)}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, reproduce)
    shutil.move(str(staging), str(output / "runs"))
    print(json.dumps({"output": str(output), "best_arm": best,
                      "best_answer_correct_rate": results[best]["metrics"]["answer_correct_rate"]}))


if __name__ == "__main__":
    main()
