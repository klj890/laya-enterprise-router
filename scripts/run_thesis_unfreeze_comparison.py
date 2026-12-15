"""Run paired frozen/last-layer-unfrozen v4 experiments."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import torch
from safetensors import safe_open

from enterprise_router.protocol import cluster_bootstrap_interval, final_action_metrics
from enterprise_router.runtime import LABELS
from enterprise_router.thesis_evidence import (
    checkpoint_replay_root, install_reserved_input_guard, replay_output, write_experiment,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_thesis_structure_comparison import (
    _run_metrics, _write_json, ensure_new_output,
)

SEEDS = (42, 17, 73)


def require_mps():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable for the frozen FP32 paired experiment")


def paired_plan(source, seeds=SEEDS, steps=900, checkpoint_root="checkpoints"):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Seeds must be nonempty and unique")
    if type(steps) is not int or steps <= 0:
        raise ValueError("Paired steps must be positive")
    plan = []
    for seed in seeds:
        for experiment, unfreeze in (("E3_frozen", 0), ("E3_unfrozen", 1)):
            plan.append({
                "experiment": experiment,
                "seed": seed,
                "source": source,
                "checkpoint": str(Path(checkpoint_root) / f"thesis-v4-{experiment.lower()}-seed{seed}"),
                "max_steps": steps,
                "patience": 12,
                "unfreeze_last_encoder_layers": unfreeze,
            })
    return plan


def audit_encoder_tail(source, candidate):
    source, candidate = Path(source), Path(candidate)
    metadata = json.loads((candidate / "training_metadata.json").read_text())
    target = set(metadata.get("unfrozen_encoder_parameter_names", []))
    target_changed = frozen_changed = decision_changed = 0
    frozen_total = decision_total = 0
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as left:
        with safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as right:
            if set(left.keys()) != set(right.keys()) or not target.issubset(left.keys()):
                raise ValueError("Source/candidate tensor keys or target declaration differ")
            for key in left.keys():
                equal = torch.equal(left.get_tensor(key), right.get_tensor(key))
                if key in target:
                    target_changed += not equal
                elif key.startswith(("encoder.", "act_head.")):
                    frozen_total += 1
                    frozen_changed += not equal
                else:
                    decision_total += 1
                    decision_changed += not equal
    if frozen_changed:
        raise ValueError(f"{frozen_changed} non-target frozen tensors changed")
    if target_changed != len(target):
        raise ValueError("Not every declared encoder-tail tensor changed")
    if not decision_changed:
        raise ValueError("No decision-layer tensor changed")
    return {
        "target_encoder_tensors": len(target),
        "target_encoder_tensors_changed": target_changed,
        "frozen_tensors": frozen_total,
        "frozen_tensors_changed": frozen_changed,
        "decision_tensors": decision_total,
        "decision_tensors_changed": decision_changed,
    }


def check_reload_nll(recomputed, expected):
    if not math.isfinite(recomputed) or abs(recomputed - expected) > 1e-7:
        raise ValueError(f"Reloaded NLL does not match selected snapshot: {recomputed} vs {expected}")


def summarize_unfreeze_runs(records):
    for record in records:
        if not math.isfinite(record.get("best_validation_nll", math.nan)):
            raise ValueError("Validation NLL must be finite")
        if record.get("test_used"):
            raise ValueError("Unfreeze comparison cannot use test data")
    identities = [(record["experiment"], record["seed"]) for record in records]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate experiment seed")
    expected = {(experiment, seed) for experiment in ("E3_frozen", "E3_unfrozen") for seed in SEEDS}
    if set(identities) != expected:
        raise ValueError("Expected every paired seed")
    enriched = [{**record, "metrics": _run_metrics(record)} for record in records]
    by_experiment = {}
    for experiment in ("E3_frozen", "E3_unfrozen"):
        runs = [record for record in enriched if record["experiment"] == experiment]
        outcomes = [row for record in runs for row in record["validation_predictions"]]
        by_experiment[experiment] = {
            "mean_validation_nll": statistics.mean(record["best_validation_nll"] for record in runs),
            "std_validation_nll": statistics.stdev(record["best_validation_nll"] for record in runs),
            "mean_accuracy": statistics.mean(record["metrics"]["classification"]["accuracy"] for record in runs),
            "mean_counterfactual": {
                key: statistics.mean(record["metrics"]["counterfactual"][key]["rate"] for record in runs)
                for key in ("switch_pairs", "irrelevant_keep_pairs", "all_four_families")
            },
            "pooled_final_action": final_action_metrics([
                {"gold_action": row["gold_action"], "final_action": row["predicted_action"],
                 "fallback_used": False, "unfinished": False} for row in outcomes
            ]),
            "mean_run_wall_seconds": statistics.mean(record["training_metadata"]["run_wall_seconds"] for record in runs),
            "runs": [{"seed": record["seed"], "best_validation_nll": record["best_validation_nll"],
                      "weight_audit": record["weight_audit"], **record["metrics"]} for record in runs],
        }
    families = sorted({row["scenario_family_id"] for record in enriched
                       for row in record["validation_predictions"]})
    paired_rows = []
    for family in families:
        effects = []
        for seed in SEEDS:
            frozen = next(record for record in enriched if record["experiment"] == "E3_frozen" and record["seed"] == seed)
            unfrozen = next(record for record in enriched if record["experiment"] == "E3_unfrozen" and record["seed"] == seed)
            left = [row for row in frozen["validation_predictions"] if row["scenario_family_id"] == family]
            right = [row for row in unfrozen["validation_predictions"] if row["scenario_family_id"] == family]
            acc_left = sum(row["predicted_action"] == row["gold_action"] for row in left) / len(left)
            acc_right = sum(row["predicted_action"] == row["gold_action"] for row in right) / len(right)
            effects.append(acc_right - acc_left)
        paired_rows.append({"scenario_family_id": family, "numerator": statistics.mean(effects), "denominator": 1})
    return {
        "by_experiment": by_experiment,
        "paired_accuracy_unfrozen_minus_frozen": cluster_bootstrap_interval(paired_rows, bounded=False),
        "mean_nll_unfrozen_minus_frozen": (
            by_experiment["E3_unfrozen"]["mean_validation_nll"]
            - by_experiment["E3_frozen"]["mean_validation_nll"]
        ),
        "test_used": False,
    }


def _training_command(record, data_dir, device):
    command = [
        sys.executable, str(ROOT / "scripts/run_with_reserved_guard.py"),
        "--module", "enterprise_router.train", "--",
        "--base-model", record["source"], "--data-dir", data_dir, "--schema", "schema.json",
        "--output", record["checkpoint"], "--device", device,
        "--epochs", "12", "--patience", "12", "--batch-size", "4", "--accumulation", "4",
        "--max-len", "256", "--head-max-len", "128", "--lr", ".00005", "--clip-grad", "1.0",
        "--seed", str(record["seed"]), "--candidate-only", "--max-steps", str(record["max_steps"]),
    ]
    if record["unfreeze_last_encoder_layers"]:
        command.extend(("--unfreeze-last-encoder-layers", "1"))
    return command


def _predict_and_check(record, data_dir, device):
    from enterprise_router.runtime import encode_rows, load_agent, load_questions, raw_logits, read_rows
    from enterprise_router.train import request_weighted_nll

    rows = read_rows(Path(data_dir) / "validation.jsonl", "validation")
    agent = load_agent(record["checkpoint"], device)
    questions = load_questions(Path(record["checkpoint"]) / "schema.json")
    items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
    logits, _ = raw_logits(agent, items)
    recomputed = request_weighted_nll(logits, rows)
    check_reload_nll(recomputed, record["best_validation_nll"])
    choices = logits.argmax(dim=1).tolist()
    predictions = [{**row, "predicted_action": LABELS[choice]} for row, choice in zip(rows, choices, strict=True)]
    del agent, logits
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return predictions, recomputed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--data-dir", default="data-v4")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--checkpoint-root", default="checkpoints")
    args = parser.parse_args(argv)
    blocked_inputs = install_reserved_input_guard()
    if args.device == "mps":
        require_mps()
    output = args.output.resolve()
    ensure_new_output(output)
    plan = paired_plan(args.source, checkpoint_root=args.checkpoint_root)
    staging = output.with_name(f".{output.name}-staging")
    runs_dir = staging / "runs"
    runs_dir.mkdir(parents=True)
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    records = []
    failure = None
    for record in plan:
        label = f"{record['experiment'].lower()}-seed{record['seed']}"
        command = _training_command(record, args.data_dir, args.device)
        with (runs_dir / f"{label}.log").open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            record.update({"status": "failed", "returncode": completed.returncode,
                           "error": f"Training failed; see runs/{label}.log"})
            records.append(record)
            failure = record
            break
        metadata = json.loads((Path(record["checkpoint"]) / "training_metadata.json").read_text())
        record.update({"status": "completed", "best_validation_nll": metadata["best_validation_nll"],
                       "training_metadata": metadata, "test_used": metadata.get("test_used", False)})
        record["weight_audit"] = audit_encoder_tail(record["source"], record["checkpoint"])
        record["validation_predictions"], record["recomputed_validation_nll"] = _predict_and_check(
            record, args.data_dir, args.device)
        records.append(record)
        _write_json(runs_dir / f"{label}-metadata.json", {key: value for key, value in record.items()
                                                          if key != "validation_predictions"})
        with (runs_dir / f"{label}-predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in record["validation_predictions"]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if failure is None:
        summary = summarize_unfreeze_runs(records)
        result = {"status": "completed", "summary": summary, "test_used": False,
                  "blocked_file_accesses": blocked_inputs,
                  "runs": [{key: value for key, value in record.items()
                            if key not in ("validation_predictions", "training_metadata")} for record in records]}
        effect = summary["paired_accuracy_unfrozen_minus_frozen"]
        conclusion = {
            "summary": (
                f"三个同起点、同 900 步配对已完成。解冻减冻结的准确率差为 {effect['estimate']:.4f}，"
                f"95% 区间为 [{effect['lower']:.4f}, {effect['upper']:.4f}]；"
                f"NLL 差为 {summary['mean_nll_unfrozen_minus_frozen']:.4f}。"
            ),
            "evidence_scope": "仅覆盖 v4 合成 validation、三个配对种子、末层解冻白名单和重载审计，未读取测试或校准。",
            "decision": "将末层解冻作为后续 RAG 与开发校准候选之一，同时保留冻结臂和全部回退。",
            "limitations": "结果仍受单一直接分类起点、合成作者和模板分布影响，不能外推为所有解冻深度或真实企业收益。",
        }
    else:
        result = {"status": "failed", "failure": failure, "completed_runs": len(records) - 1,
                  "blocked_file_accesses": blocked_inputs, "test_used": False}
        conclusion = {
            "summary": f"{failure['experiment']} seed{failure['seed']} 训练失败，已保留日志。",
            "evidence_scope": "仅覆盖本次配对执行失败，缺少完整多种子结果。",
            "decision": "停止本轮解冻汇总，先定位日志中的训练失败，不读取测试。",
            "limitations": "不能根据不完整配对判断末层解冻收益。",
        }
    protocol = {"experiment": "V4-UNFREEZE", "source": args.source, "data_dir": args.data_dir,
                "device": args.device, "precision": "fp32", "plan": plan, "test_used": False}
    reproduce = (f"PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
                 f"scripts/run_thesis_unfreeze_comparison.py --source {args.source} "
                 f"--data-dir {args.data_dir} --output {replay_output(output)} --device {args.device} "
                 f"--checkpoint-root {checkpoint_replay_root(args.checkpoint_root, output)}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, reproduce)
    shutil.move(str(runs_dir), str(output / "runs"))
    staging.rmdir()
    print(json.dumps({"output": str(output), "status": result["status"]}))
    return 0 if failure is None else 1


if __name__ == "__main__":
    main()
