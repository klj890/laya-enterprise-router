"""Evaluate train-only final/history/full-state surface baselines on V4 development splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from enterprise_router.history_baselines import VIEWS, fit_centroid, predict_centroid
from enterprise_router.runtime import read_rows
from enterprise_router.thesis_evidence import install_reserved_input_guard, refresh_manifest, replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_thesis_structure_comparison import _run_metrics


def _write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data-v4")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    blocked = install_reserved_input_guard()
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    data_dir = Path(args.data_dir)
    train = read_rows(data_dir / "train.jsonl", "train")
    partitions = {split: read_rows(data_dir / f"{split}.jsonl", split)
                  for split in ("validation", "calibration")}
    results = {}
    predictions_to_save = []
    for view in VIEWS:
        model = fit_centroid(train, view)
        split_results = {}
        for split, rows in partitions.items():
            actions = predict_centroid(model, rows, view)
            predicted = [{**row, "predicted_action": action} for row, action in zip(rows, actions, strict=True)]
            split_results[split] = _run_metrics({"validation_predictions": predicted})
            predictions_to_save.append((view, split, predicted))
        results[view] = split_results
    structure = json.loads((ROOT / "reports/thesis-experiments/V4-STRUCTURE-V3/result.json").read_text())
    unfreeze = json.loads((ROOT / "reports/thesis-experiments/V4-UNFREEZE-V3/result.json").read_text())
    comparison = {
        "E1": structure["summary"]["by_experiment"]["E1"],
        "E2": structure["summary"]["by_experiment"]["E2"],
        "E3_unfrozen": unfreeze["summary"]["by_experiment"]["E3_unfrozen"],
    }
    result = {"status": "completed", "views": results, "model_comparison": comparison,
              "blocked_file_accesses": blocked, "test_used": False}
    protocol = {
        "experiment": "HISTORY-SURFACE-BASELINE-V1",
        "fit": "train-only TF-IDF character 2-4 gram normalized class centroid",
        "views": VIEWS,
        "ngram_min": 2,
        "ngram_max": 4,
        "evaluation": "validation/calibration unchanged; no tuning",
        "data_manifest_sha256": hashlib.sha256((data_dir / "manifest.json").read_bytes()).hexdigest(),
        "test_used": False,
    }
    history = results["history_only"]["validation"]
    history_accuracy = history["classification"]["accuracy"]
    history_family = history["counterfactual"]["all_four_families"]["rate"]
    conclusion = {
        "summary": (
            f"history-only validation 准确率为 {history_accuracy:.4f}，整族四项全对为 {history_family:.4f}；"
            f"E1/E2/解冻均值为 {comparison['E1']['mean_accuracy']:.4f}/"
            f"{comparison['E2']['mean_accuracy']:.4f}/{comparison['E3_unfrozen']['mean_accuracy']:.4f}，"
            f"整族全对均值仅为 {comparison['E1']['mean_counterfactual']['all_four_families']:.4f}/"
            f"{comparison['E2']['mean_counterfactual']['all_four_families']:.4f}/"
            f"{comparison['E3_unfrozen']['mean_counterfactual']['all_four_families']:.4f}。"
        ),
        "evidence_scope": "V4 train 拟合的三种固定字符 n-gram 质心视图，validation/calibration 原样评估；无神经网络训练或参数选择。",
        "decision": "固定历史措辞可解释大部分表观表现，暂停同分布模型追加训练，优先验证独立作者和非固定动作措辞。",
        "limitations": "简单基线与模型结构不同，不能直接归因模型内部机制；当前数据仍为同一合成作者及开发分布。",
    }
    command = (f"PYTHONPATH=src .venv/bin/python scripts/run_thesis_history_baseline.py "
               f"--data-dir {args.data_dir} --output {replay_output(output)}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    runs = output / "runs"
    runs.mkdir()
    for view, split, predicted in predictions_to_save:
        _write_jsonl(runs / f"{view}-{split}.jsonl", predicted)
    refresh_manifest(output)
    print(json.dumps({"output": str(output), "history_only_validation": history}))


if __name__ == "__main__":
    main()
