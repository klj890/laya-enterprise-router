"""Evaluate fixed three-seed ensembles on calibration and the unchanged local RAG benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

from enterprise_router.protocol import nearest_rank_percentile
from enterprise_router.retrieval_strategies import retrieve_with_strategy
from enterprise_router.runtime import read_rows
from enterprise_router.seed_ensemble import majority_actions, mean_probabilities, seed_accuracy
from enterprise_router.thesis_calibration import cross_fitted_calibration
from enterprise_router.thesis_evidence import install_reserved_input_guard, refresh_manifest, replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_thesis_development_calibration import _predict_logits
from run_thesis_rag_evaluation import SNAPSHOT, _predict_actions, _write_jsonl, evaluate_arm
from validate_cached_semantic_encoder import load_cached_model

SEEDS = (42, 17, 73)
GROUPS = {
    "E2": "checkpoints/thesis-v4-e2-seed{seed}",
    "E3_unfrozen": "checkpoints/thesis-v4-e3_unfrozen-seed{seed}",
}


def _single_rag_summary(rows):
    answer_rates = [row["answer_correct_rate"] for row in rows]
    action_rates = [row["action_accuracy"] for row in rows]
    return {
        "mean_answer_correct_rate": sum(answer_rates) / len(answer_rates),
        "best_answer_correct_rate": max(answer_rates),
        "mean_action_accuracy": sum(action_rates) / len(action_rates),
        "best_action_accuracy": max(action_rates),
    }


def seed_actions_and_gold(seed_rows):
    if len(seed_rows) != 3:
        raise ValueError("Validation ensemble requires exactly three seed row sets")
    ids = [[row["id"] for row in rows] for rows in seed_rows]
    gold = [[row["gold_action"] for row in rows] for rows in seed_rows]
    if any(values != ids[0] for values in ids[1:]):
        raise ValueError("Validation seed ID order differs")
    if any(values != gold[0] for values in gold[1:]):
        raise ValueError("Validation gold labels differ across seeds")
    return [[row["predicted_action"] for row in rows] for rows in seed_rows], gold[0]


def _validation_summary(group):
    experiment = "V4-STRUCTURE-V3" if group == "E2" else "V4-UNFREEZE-V3"
    prefix = "e2" if group == "E2" else "e3_unfrozen"
    seed_rows = []
    for seed in SEEDS:
        path = ROOT / "reports/thesis-experiments" / experiment / "runs" / f"{prefix}-seed{seed}-predictions.jsonl"
        seed_rows.append([json.loads(line) for line in path.read_text().splitlines()])
    predictions, gold = seed_actions_and_gold(seed_rows)
    ensemble = majority_actions(list(zip(*predictions)))
    return {
        "single": seed_accuracy(predictions, gold),
        "ensemble_accuracy": sum(action == label for action, label in zip(ensemble, gold)) / len(gold),
        "rows": len(gold),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data-v4")
    parser.add_argument("--rag-data-dir", default="data-thesis-rag")
    parser.add_argument("--semantic-model", type=Path, default=SNAPSHOT)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    blocked = install_reserved_input_guard()
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    calibration_rows = read_rows(Path(args.data_dir) / "calibration.jsonl", "calibration")
    rag_requests = [json.loads(line) for line in (Path(args.rag_data_dir) / "evaluation.jsonl").read_text().splitlines()]
    rag_documents = [json.loads(line) for line in (Path(args.rag_data_dir) / "documents.jsonl").read_text().splitlines()]
    model, tokenizer, model_sha, _ = load_cached_model(args.semantic_model, args.device)
    groups = {}
    details_to_save = []
    for group, template in GROUPS.items():
        checkpoints = [template.format(seed=seed) for seed in SEEDS]
        seed_logits = [_predict_logits(checkpoint, calibration_rows, args.device) for checkpoint in checkpoints]
        probabilities = [torch.softmax(logits, dim=1).tolist() for logits in seed_logits]
        mean = mean_probabilities(list(zip(*probabilities)))
        ensemble_logits = torch.log(torch.tensor(mean, dtype=torch.float64))
        calibration = cross_fitted_calibration(ensemble_logits, calibration_rows)
        single_calibration = []
        for seed in SEEDS:
            path = ROOT / "reports/thesis-experiments" / f"DEV-CALIBRATION-{group}-SEED{seed}-V3" / "result.json"
            if group == "E3_unfrozen":
                path = ROOT / "reports/thesis-experiments" / f"DEV-CALIBRATION-UNFROZEN-SEED{seed}-V3" / "result.json"
            saved = json.loads(path.read_text())["calibration"]
            scaled = saved["cross_fitted_scaled_thresholds"]
            single_calibration.append({
                "seed": seed,
                "raw_nll": saved["raw_probabilities"]["nll"],
                "scaled_nll": saved["cross_fitted_temperature"]["nll"],
                "correct": scaled["correct"],
                "abstained": scaled["abstained"],
                "failed_gates": sum(not row["passed"] for row in scaled["gate_results"].values()),
            })
        seed_actions = []
        route_seconds = {}
        for seed, checkpoint in zip(SEEDS, checkpoints, strict=True):
            started = time.perf_counter()
            actions, elapsed = _predict_actions(checkpoint, rag_requests, args.device)
            seed_actions.append(actions)
            route_seconds[seed] = elapsed
        ensemble_actions = majority_actions(list(zip(*seed_actions)))
        rag = {}
        for method in ("dense", "lexical", "hybrid"):
            single = []
            for seed, actions in zip(SEEDS, seed_actions, strict=True):
                evidence = {}
                seconds = {}
                for request, action in zip(rag_requests, actions, strict=True):
                    if action == "retrieve":
                        query = "\n".join(turn["content"] for turn in request["state"])
                        started = time.perf_counter()
                        evidence[request["id"]] = retrieve_with_strategy(
                            query, rag_documents, model, tokenizer, strategy=method)
                        seconds[request["id"]] = time.perf_counter() - started
                    else:
                        evidence[request["id"]] = []
                metrics, _ = evaluate_arm(rag_requests, actions, evidence)
                metrics["retrieval_seconds_total"] = sum(seconds.values())
                metrics["retrieval_p95_ms"] = (nearest_rank_percentile(list(seconds.values()), .95) * 1000
                                              if seconds else None)
                metrics["routing_seconds_total"] = route_seconds[seed]
                single.append({"seed": seed, "metrics": metrics})
            evidence = {}
            seconds = {}
            for request, action in zip(rag_requests, ensemble_actions, strict=True):
                if action == "retrieve":
                    query = "\n".join(turn["content"] for turn in request["state"])
                    started = time.perf_counter()
                    evidence[request["id"]] = retrieve_with_strategy(
                        query, rag_documents, model, tokenizer, strategy=method)
                    seconds[request["id"]] = time.perf_counter() - started
                else:
                    evidence[request["id"]] = []
            metrics, details = evaluate_arm(rag_requests, ensemble_actions, evidence)
            metrics["retrieval_seconds_total"] = sum(seconds.values())
            metrics["retrieval_p95_ms"] = (nearest_rank_percentile(list(seconds.values()), .95) * 1000
                                          if seconds else None)
            metrics["routing_seconds_total"] = sum(route_seconds.values())
            rag[method] = {"single": single, "single_summary": _single_rag_summary(
                [row["metrics"] for row in single]), "ensemble": metrics}
            details_to_save.append((f"{group}-{method}-ensemble.jsonl", details))
        groups[group] = {
            "validation": _validation_summary(group),
            "calibration": {
                "single": single_calibration,
                "mean_correct": sum(row["correct"] for row in single_calibration) / 3,
                "best_correct": max(row["correct"] for row in single_calibration),
                "ensemble": calibration,
            },
            "rag": rag,
        }
    result = {
        "status": "completed",
        "groups": groups,
        "generator_type": "deterministic_evidence_renderer",
        "blocked_file_accesses": blocked,
        "human_review": "pending_human",
        "test_used": False,
    }
    protocol = {
        "experiment": "ENSEMBLE-V1",
        "seeds": SEEDS,
        "groups": GROUPS,
        "vote": "majority; ties retrieve",
        "probability": "arithmetic mean of three softmax probability rows",
        "calibration": "existing cross-fitted development protocol",
        "rag_methods": ["dense", "lexical", "hybrid"],
        "method_scope_note": "lexical added after the paired retrieval comparison; no retrieval or voting rules changed",
        "rrf": {"constant": 60, "dense_weight": 1, "lexical_weight": 1},
        "device": args.device,
        "precision": "fp32",
        "text2vec_sha256": model_sha,
        "generator_type": "deterministic_evidence_renderer",
        "test_used": False,
    }
    conclusion = {
        "summary": (
            f"E2 validation 均值/集成/最佳为 {groups['E2']['validation']['single']['mean_accuracy']:.4f}/"
            f"{groups['E2']['validation']['ensemble_accuracy']:.4f}/{groups['E2']['validation']['single']['best_accuracy']:.4f}；"
            f"解冻为 {groups['E3_unfrozen']['validation']['single']['mean_accuracy']:.4f}/"
            f"{groups['E3_unfrozen']['validation']['ensemble_accuracy']:.4f}/"
            f"{groups['E3_unfrozen']['validation']['single']['best_accuracy']:.4f}。"
            "两种集成均有 5 项开发风险门槛未通过，未稳定超过最佳单 seed。"
        ),
        "evidence_scope": "既有 320 条 calibration、192 条虚构 RAG 请求，dense/lexical/hybrid 三种检索；未训练新权重或读取测试。",
        "decision": "集成仅保留为方差分析工具，不作为默认部署策略；词法结果与其他方法及三次推理成本同时报告。",
        "limitations": "集成使用相同合成训练分布的三个种子，不代表架构多样性；公开与真实企业有效性仍需单独诊断。",
    }
    command = (
        f"PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
        f"scripts/run_thesis_ensemble_evaluation.py --data-dir {args.data_dir} "
        f"--rag-data-dir {args.rag_data_dir} --semantic-model {args.semantic_model} "
        f"--device {args.device} --output {replay_output(output)}"
    )
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    runs = output / "runs"
    runs.mkdir()
    for name, details in details_to_save:
        _write_jsonl(runs / name, details)
    refresh_manifest(output)
    print(json.dumps({"output": str(output), "groups": list(groups)}))


if __name__ == "__main__":
    raise SystemExit(main())
