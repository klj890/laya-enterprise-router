"""Generate the v3 phase-0 protocol, baseline, manifest, and design review."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from enterprise_router.protocol import build_freeze_manifest, wilson_interval


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def evaluation_protocol(frozen_at, performance=None):
    budgets = {"short_single_p95_ms": 60, "long_2_task_p95_ms": None,
               "long_4_task_p95_ms": None, "long_8_task_p95_ms": None}
    if performance:
        budgets.update(performance.get("frozen_budgets_ms", {}))
    status = "frozen" if all(value is not None for value in budgets.values()) else "draft_pending_performance"
    return {
        "version": 3,
        "status": status,
        "frozen_at": frozen_at,
        "scope": "synthetic local development benchmark; not production acceptance",
        "labels": ["retrieve", "skip", "clarify"],
        "decision_rule": "unrounded point estimates determine pass; intervals are disclosure only",
        "metric_definitions": {
            "retrieve_recall": "gold retrieve whose final action dispatches local RAG",
            "skip_correct": "gold skip whose final action is direct handling or the annotated live tool",
            "clarify_recall": "gold clarify whose final action requests user-suppliable missing input",
            "nonrag_rag_misfire": "gold skip or clarify whose final action dispatches RAG",
            "fallback_rate": "request uses any secondary decision; long request triggers if any subtask does",
            "unfinished_rate": "abstain, unsupported, exception, timeout, missing gold subtask, or unverifiable coverage",
            "long_request_exact_completion": "all gold subtasks covered and correct with dependencies/constraints preserved and no extra erroneous execution",
        },
        "thresholds": {
            "retrieve_recall": {"minimum": .95},
            "skip_correct": {"minimum": .90},
            "skip_rag_misfire": {"maximum": .10},
            "skip_wrong_clarify": {"maximum": .10},
            "clarify_recall": {"minimum": .90},
            "clarify_rag_misfire": {"maximum": .10},
            "nonrag_rag_misfire": {"maximum": .10},
            "fallback_rate_short": {"maximum": .10},
            "fallback_rate_long_request": {"maximum": .10},
            "fallback_rate_long_subtask": {"maximum": .10},
            "unfinished_rate_short": {"maximum": .10},
            "unfinished_rate_long_request": {"maximum": .10},
            "unfinished_rate_long_subtask": {"maximum": .10},
            "long_request_exact_completion_overall": {"minimum": .80},
            "long_request_exact_completion_2_tasks": {"minimum": .80},
            "long_request_exact_completion_4_tasks": {"minimum": .80},
            "long_request_exact_completion_8_tasks": {"minimum": .80},
        },
        "failure_semantics": {
            "failed_final_actions": ["abstain", "unsupported", "error", "timeout", "missing"],
            "wrong_but_completed": "counts as action error and long-request failure, not runtime unfinished unless separately flagged",
            "rag_evidence_fields": ["rag_dispatch_count", "external_rag_call_count"],
        },
        "support_envelope": {
            "short_classifier_max_len": 256, "head_max_len": 128,
            "whole_request_token_buckets": [512, 1024, 4096],
            "task_count_buckets": [2, 4, 8],
            "unsupported_behavior": "explicit unsupported/abstain; never silent task loss",
        },
        "latency_budgets": budgets,
        "statistics": {
            "short": {"method": "wilson", "confidence": .95,
                      "z": 1.959963984540054},
            "long": {"method": "scenario_family_cluster_bootstrap_linear",
                     "iterations": 10_000, "seed": 20_260_928,
                     "minimum_families": 30, "minimum_valid_iterations": 9_500},
        },
        "experiment_matrix": {
            "E0": "run-3 plus v3 policy; no weight update",
            "E1": "run-3 start plus v3 three-way decision head",
            "E2": "run-3 encoder start plus versioned factorized heads",
            "E3": "conditional winner with one or two final encoder layers unfrozen",
            "maximum_configurations": 4, "maximum_training_runs": 7,
            "screening_seed": 42, "confirmation_seeds": [17, 73],
        },
        "selection_rule": {
            "metric": "request-weighted validation NLL at temperature 1",
            "long_request_weighting": "average subtask NLL within request, then weight requests equally",
            "multi_seed": "lowest arithmetic mean validation NLL; export lowest-NLL seed; tie order 42,17,73",
            "factorized_probabilities": {"retrieve": "clear*knowledge", "skip": "clear*(1-knowledge)",
                                         "clarify": "1-clear"},
            "factorized_loss": "equal clear/knowledge weights; mask knowledge when task unclear; normalize per request",
        },
        "calibration_split_rule": {
            "base_total": 360, "temperature_fit": 180, "policy_selection": 180,
            "balanced_by": ["domain", "gold_action"], "domain_thresholds": False,
            "long_policy": "global only; independent long thresholds require >=30 requests per gold action and >=120 total",
            "training_candidates_must_not_calibrate": True,
        },
        "test_access_policy": {
            "v1_v2_test": "seen diagnostic only",
            "v3_newtest": "generated and hashed before training; never used for model, epoch, threshold, budget, or implementation selection",
            "failed_newtest": "becomes diagnostic; next claim requires a new unseen test",
        },
    }


def baseline_report():
    evaluation = read_json(ROOT / "reports/evaluation-v2.json")
    environment = read_json(ROOT / "reports/environment.json")
    data_manifest = read_json(ROOT / "data-v2/manifest.json")
    result = {"scope": "v2 seen diagnostic baseline; not v3 acceptance",
              "device_evidence": environment, "precision": "fp32",
              "data_manifest_sha256": data_manifest.get("sha256", {}), "models": {}}
    for key in ("baseline", "trained"):
        item = evaluation[key]
        result["models"][key] = {
            "checkpoint": item.get("checkpoint"), "raw": item.get("agent_calibrated"),
            "final_policy": item.get("deployment_policy"),
            "routing": item.get("deployment_routing"),
            "deployment_timing": item.get("deployment_timing"),
            "truncated_rows": item.get("truncated_rows"),
        }
    trained = result["models"]["trained"]["raw"]["class_metrics"]
    result["diagnostic_intervals"] = {
        "trained_retrieve_recall": wilson_interval(round(trained["retrieve"]["recall"] * trained["retrieve"]["support"]),
                                                    trained["retrieve"]["support"]),
        "trained_clarify_recall": wilson_interval(round(trained["clarify"]["recall"] * trained["clarify"]["support"]),
                                                   trained["clarify"]["support"]),
    }
    return result


def manifest_paths(protocol_path):
    paths = [ROOT / "docs/plans/2026-09-28-rag-routing-precision.md", protocol_path,
             ROOT / "schema.json", ROOT / "requirements.lock.txt", ROOT / "run.sh"]
    for directory, patterns in (("src", ("*.py",)), ("tests", ("*.py",)),
                                ("scripts", ("*.py",)), ("data", ("*.json", "*.jsonl")),
                                ("data-v2", ("*.json", "*.jsonl"))):
        for pattern in patterns:
            paths.extend(sorted((ROOT / directory).rglob(pattern)))
    for checkpoint in ("base", "run-2", "run-3"):
        for name in ("model.safetensors", "rl_agent_config.json", "policy.json", "training_metadata.json"):
            path = ROOT / "checkpoints" / checkpoint / name
            if path.is_file():
                paths.append(path)
    for name in ("phase0-performance.json", "perf-v3-pilot.json"):
        path = ROOT / "reports" / name
        if path.is_file():
            paths.append(path)
    return paths


def design_review(protocol):
    budgets_ready = protocol["status"] == "frozen"
    return "\n".join([
        "# v3 阶段0设计评审",
        "",
        f"状态：{'通过' if budgets_ready else '未完成：等待真实MPS性能预实验填入长路径预算'}。",
        "",
        "## 已冻结决策",
        "",
        "- 最终动作按retrieve/skip/clarify分别验收，全部skip改成clarify不能通过。",
        "- 合成开发验收由未四舍五入点估计决定；短集Wilson、长集家族聚类bootstrap只披露不确定性。",
        "- 短/长兜底率和未完成率均不超过10%；长请求总体及2/4/8任务桶完全正确率均不低于80%。",
        "- E1/E2只按temperature=1的请求加权validation NLL选择；候选冻结前禁止读取calibration。",
        "- v3 newtest不参与模型、epoch、阈值、预算或实现选择。",
        "",
        "## 未实现能力",
        "",
        "- 当前运行时仍只有旧skip阈值策略，未实现双头、灰区、多任务拆分或覆盖拒绝。",
        "- 当前训练器仍会在训练末尾自动校准；进入E1/E2前必须拆开训练与校准阶段。",
        ("- MPS长文本预实验已完成并冻结预算；它只证明给定结构化任务跨度后的计算基线，不证明语义拆分能力。"
         if budgets_ready else "- MPS长文本预实验尚未完成，本阶段不得标记通过或进入data-v3构建。"),
        "",
        "## 前置验收",
        "",
        f"- 协议统计与动作门槛：已冻结。",
        f"- 冻结清单：由同次脚本生成。",
        f"- 旧v2基线：由同次脚本生成，仅作已见诊断。",
        f"- 长路径2/4/8任务预算：{'已冻结' if budgets_ready else '待性能预实验'}。",
        "",
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--performance", default=None)
    args = parser.parse_args(argv)
    output = (ROOT / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    performance = read_json(ROOT / args.performance) if args.performance else None
    frozen_at = datetime.now(timezone.utc).isoformat()
    protocol = evaluation_protocol(frozen_at, performance)
    protocol_path = output / "evaluation-protocol-v3.json"
    manifest_path = output / "freeze-manifest-v3.json"
    write_json(protocol_path, protocol)
    write_json(output / "phase0-baseline.json", baseline_report())
    entries = build_freeze_manifest(ROOT, manifest_paths(protocol_path), excluded=[manifest_path])
    final_path = ROOT / "checkpoints/final"
    write_json(manifest_path, {"version": 3, "created_at": frozen_at,
                               "self_excluded": str(manifest_path.relative_to(ROOT)),
                               "final_symlink_target": str(final_path.resolve()), "entries": entries})
    (output / "phase0-design-review.md").write_text(design_review(protocol), encoding="utf-8")
    print(json.dumps({"status": protocol["status"], "files": [str(protocol_path), str(manifest_path),
          str(output / "phase0-baseline.json"), str(output / "phase0-design-review.md")]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
