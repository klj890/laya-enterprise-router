"""Run and summarize the v4 E1/E2 multi-seed structure comparison."""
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

from enterprise_router.evaluate import classification_metrics
from enterprise_router.protocol import cluster_bootstrap_interval, final_action_metrics
from enterprise_router.runtime import LABELS
from enterprise_router.thesis_evidence import (
    checkpoint_replay_root, install_reserved_input_guard, replay_output, write_experiment,
)

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 17, 73)


def ensure_new_output(path):
    path = Path(path)
    staging = path.with_name(f".{path.name}-staging")
    if path.exists() or staging.exists():
        raise FileExistsError(f"Experiment output already exists: {path} or {staging}")


def structure_plan(data_dir, checkpoint_root, seeds=SEEDS):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Seeds must be nonempty and unique")
    plan = []
    for seed in seeds:
        for experiment in ("E1", "E2"):
            checkpoint = Path(checkpoint_root) / f"thesis-v4-{experiment.lower()}-seed{seed}"
            arguments = {
                "base_model": "checkpoints/run-3",
                "data_dir": str(data_dir),
                "schema": "schema.json",
                "output": str(checkpoint),
                "device": "mps",
                "epochs": 12,
                "patience": 3,
                "batch_size": 4,
                "accumulation": 4,
                "max_len": 256,
                "head_max_len": 128,
                "lr": .00005,
                "clip_grad": 1.0,
                "seed": seed,
            }
            plan.append({"experiment": experiment, "seed": seed, "checkpoint": str(checkpoint),
                         "training_arguments": arguments})
    return plan


def _counterfactual_metrics(rows):
    families = {}
    for row in rows:
        families.setdefault(row["scenario_family_id"], []).append(row)
    switch_correct = keep_correct = family_correct = 0
    switch_total = keep_total = 0
    for family_rows in families.values():
        for row in family_rows:
            if row["counterfactual_role"] == "irrelevant_keep":
                source = next(item for item in family_rows
                              if item["counterfactual_role"] != "irrelevant_keep"
                              and item["gold_action"] == row["keep_source_action"])
                keep_correct += (row["predicted_action"] == row["gold_action"]
                                 and source["predicted_action"] == source["gold_action"])
                keep_total += 1
        originals = [row for row in family_rows if row["counterfactual_role"] != "irrelevant_keep"]
        for index, left in enumerate(originals):
            for right in originals[index + 1:]:
                switch_correct += (left["predicted_action"] == left["gold_action"]
                                   and right["predicted_action"] == right["gold_action"])
                switch_total += 1
        family_correct += all(row["predicted_action"] == row["gold_action"] for row in family_rows)
    return {
        "switch_pairs": {"correct": switch_correct, "total": switch_total,
                         "rate": switch_correct / switch_total if switch_total else None},
        "irrelevant_keep_pairs": {"correct": keep_correct, "total": keep_total,
                                  "rate": keep_correct / keep_total if keep_total else None},
        "all_four_families": {"correct": family_correct, "total": len(families),
                              "rate": family_correct / len(families) if families else None},
    }


def _run_metrics(record):
    rows = record["validation_predictions"]
    truth = [row["gold_action"] for row in rows]
    predicted = [row["predicted_action"] for row in rows]
    outcomes = [{"gold_action": row["gold_action"], "final_action": row["predicted_action"],
                 "fallback_used": False, "unfinished": False} for row in rows]
    by_execution = {}
    for execution in ("direct", "live_tool"):
        selected = [row for row in rows if row["expected_execution"] == execution]
        correct = sum(row["predicted_action"] == row["gold_action"] for row in selected)
        by_execution[execution] = {"correct": correct, "total": len(selected),
                                   "rate": correct / len(selected) if selected else None}
    return {
        "classification": classification_metrics(truth, predicted),
        "final_action": final_action_metrics(outcomes),
        "counterfactual": _counterfactual_metrics(rows),
        "skip_by_execution": by_execution,
    }


def summarize_structure_runs(records):
    for record in records:
        if not math.isfinite(record.get("best_validation_nll", math.nan)):
            raise ValueError("Validation NLL must be finite")
        if record.get("test_used"):
            raise ValueError("Structure comparison cannot use test data")
    identities = [(record["experiment"], record["seed"]) for record in records]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate experiment seed")
    expected = {(experiment, seed) for experiment in ("E1", "E2") for seed in SEEDS}
    if set(identities) != expected:
        raise ValueError(f"Expected all experiment seeds: {sorted(expected)}")

    enriched = []
    for record in records:
        metrics = _run_metrics(record)
        enriched.append({**record, "metrics": metrics})
    by_experiment = {}
    for experiment in ("E1", "E2"):
        runs = [record for record in enriched if record["experiment"] == experiment]
        outcomes = [row for record in runs for row in record["validation_predictions"]]
        by_experiment[experiment] = {
            "seeds": [record["seed"] for record in runs],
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
            "runs": [{"seed": record["seed"], "best_validation_nll": record["best_validation_nll"],
                      **record["metrics"]} for record in runs],
        }
    families = sorted({row["scenario_family_id"] for record in enriched
                       for row in record["validation_predictions"]})
    paired_rows = []
    for family in families:
        effects = []
        for seed in SEEDS:
            run_e1 = next(record for record in enriched if record["experiment"] == "E1" and record["seed"] == seed)
            run_e2 = next(record for record in enriched if record["experiment"] == "E2" and record["seed"] == seed)
            rows_e1 = [row for row in run_e1["validation_predictions"] if row["scenario_family_id"] == family]
            rows_e2 = [row for row in run_e2["validation_predictions"] if row["scenario_family_id"] == family]
            acc_e1 = sum(row["predicted_action"] == row["gold_action"] for row in rows_e1) / len(rows_e1)
            acc_e2 = sum(row["predicted_action"] == row["gold_action"] for row in rows_e2) / len(rows_e2)
            effects.append(acc_e2 - acc_e1)
        paired_rows.append({"scenario_family_id": family, "numerator": statistics.mean(effects), "denominator": 1})
    selected = min(by_experiment, key=lambda name: by_experiment[name]["mean_validation_nll"])
    unfreeze_source = min(
        (record for record in enriched if record["experiment"] == "E1"),
        key=lambda record: record["best_validation_nll"],
    )
    return {
        "by_experiment": by_experiment,
        "paired_accuracy_e2_minus_e1": cluster_bootstrap_interval(paired_rows, bounded=False),
        "selection": {
            "metric": "mean request-weighted validation NLL",
            "selected_experiment": selected,
            "unfreeze_source": {
                "experiment": "E1",
                "seed": unfreeze_source["seed"],
                "checkpoint": unfreeze_source["checkpoint"],
                "validation_nll": unfreeze_source["best_validation_nll"],
            },
        },
        "test_used": False,
    }


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _predict_validation(record, data_dir, base_model, device):
    import torch
    from enterprise_router.runtime import encode_rows, load_agent, load_questions, raw_logits, read_rows

    rows = read_rows(Path(data_dir) / "validation.jsonl", "validation")
    checkpoint = record["checkpoint"]
    if record["experiment"] == "E1":
        agent = load_agent(checkpoint, device)
        questions = load_questions(Path(checkpoint) / "schema.json")
        items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
        logits, _ = raw_logits(agent, items)
        choices = logits.argmax(dim=1).tolist()
        del agent, logits
    else:
        from enterprise_router.factorized import factorized_probabilities, load_factorized_checkpoint
        from enterprise_router.train_factorized import raw_factorized_logits

        agent = load_agent(base_model, device)
        questions = load_questions(Path(base_model) / "schema.json")
        items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
        model, _, _ = load_factorized_checkpoint(checkpoint, device)
        clear, knowledge = raw_factorized_logits(model, agent, items, 4)
        choices = factorized_probabilities(clear, knowledge).argmax(dim=1).tolist()
        del agent, model, clear, knowledge
    predictions = [{**row, "predicted_action": LABELS[choice]} for row, choice in zip(rows, choices, strict=True)]
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return predictions


def _training_command(record, device):
    args = record["training_arguments"]
    module = "train" if record["experiment"] == "E1" else "train_factorized"
    command = [sys.executable, str(ROOT / "scripts/run_with_reserved_guard.py"),
               "--module", f"enterprise_router.{module}", "--"]
    for key in ("base_model", "data_dir", "schema", "output", "device", "epochs", "patience",
                "batch_size", "accumulation", "max_len", "head_max_len", "lr", "clip_grad", "seed"):
        command.extend((f"--{key.replace('_', '-')}", str(args[key])))
    command[command.index("--device") + 1] = device
    if record["experiment"] == "E1":
        command.append("--candidate-only")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data-v4")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--base-model", default="checkpoints/run-3")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--seeds", default="42,17,73")
    args = parser.parse_args(argv)
    blocked_inputs = install_reserved_input_guard()
    output = args.output.resolve()
    ensure_new_output(output)
    seeds = tuple(int(value) for value in args.seeds.split(","))
    if seeds != SEEDS:
        parser.error("The frozen comparison requires seeds 42,17,73")
    plan = structure_plan(args.data_dir, args.checkpoint_root, seeds)
    staging = output.with_name(f".{output.name}-staging")
    runs_dir = staging / "runs"
    runs_dir.mkdir(parents=True)
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    records = []
    failure = None
    for planned in plan:
        record = {**planned, "training_arguments": {**planned["training_arguments"], "device": args.device}}
        label = f"{record['experiment'].lower()}-seed{record['seed']}"
        command = _training_command(record, args.device)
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
        record.update({
            "status": "completed",
            "best_validation_nll": metadata["best_validation_nll"],
            "training_metadata": metadata,
            "test_used": metadata.get("test_used", False),
        })
        record["validation_predictions"] = _predict_validation(record, args.data_dir, args.base_model, args.device)
        records.append(record)
        _write_json(runs_dir / f"{label}-metadata.json", {key: value for key, value in record.items()
                                                          if key != "validation_predictions"})
        with (runs_dir / f"{label}-predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in record["validation_predictions"]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    if failure is None:
        summary = summarize_structure_runs(records)
        result = {"status": "completed", "summary": summary, "test_used": False,
                  "blocked_file_accesses": blocked_inputs,
                  "runs": [{key: value for key, value in record.items()
                            if key not in ("validation_predictions", "training_metadata")} for record in records]}
        selected = summary["selection"]["selected_experiment"]
        effect = summary["paired_accuracy_e2_minus_e1"]
        conclusion = {
            "summary": (
                f"E1/E2 三个种子已完成。validation NLL 选择了 {selected}；"
                f"E2-E1 配对准确率差为 {effect['estimate']:.4f}，"
                f"95% 区间为 [{effect['lower']:.4f}, {effect['upper']:.4f}]。"
            ),
            "evidence_scope": "仅覆盖 v4 合成 train/validation、三个种子和原始三路动作，未读取测试或校准数据。",
            "decision": (
                f"RAG 与开发校准保留 {selected} 结构候选；"
                f"解冻对照采用 {summary['selection']['unfreeze_source']['checkpoint']}，并保留另一结构结果。"
            ),
            "limitations": "结构差异仍受共享模板、待人工复核标签和单一基础检查点影响，不能外推为普遍结构优劣。",
        }
    else:
        result = {"status": "failed", "failure": failure, "completed_runs": len(records) - 1,
                  "blocked_file_accesses": blocked_inputs, "test_used": False}
        conclusion = {
            "summary": f"{failure['experiment']} seed{failure['seed']} 训练失败，已保留日志和此前运行。",
            "evidence_scope": "仅覆盖本次 v4 训练执行失败，没有完整结构比较结果。",
            "decision": "停止本轮结构汇总，先根据保存日志定位训练失败，不读取测试。",
            "limitations": "缺少完整多种子结果，不能判断结构收益或选择解冻起点。",
        }
    protocol = {"experiment": "V4-STRUCTURE", "data_dir": str(Path(args.data_dir).resolve()),
                "device": args.device, "precision": "fp32", "plan": plan, "test_used": False}
    reproduce = (f"PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
                 f"scripts/run_thesis_structure_comparison.py --data-dir {args.data_dir} "
                 f"--output {replay_output(output)} --device {args.device} --base-model {args.base_model} "
                 f"--checkpoint-root {checkpoint_replay_root(args.checkpoint_root, output)} --seeds {args.seeds}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, reproduce)
    shutil.move(str(runs_dir), str(output / "runs"))
    staging.rmdir()
    print(json.dumps({"output": str(output), "status": result["status"]}))
    return 0 if failure is None else 1


if __name__ == "__main__":
    main()
