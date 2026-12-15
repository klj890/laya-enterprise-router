"""Freeze key experiment inputs and recursively refresh all experiment manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.thesis_evidence import refresh_manifest, replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 17, 73)


def _sha(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing frozen input: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _update_protocol(root, experiment, updates):
    path = root / experiment / "protocol.json"
    protocol = json.loads(path.read_text())
    protocol.update(updates)
    path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def validation_prediction_hashes():
    hashes = {}
    for group, experiment, prefix in (("E2", "V4-STRUCTURE-V3", "e2"),
                                      ("E3_unfrozen", "V4-UNFREEZE-V3", "e3_unfrozen")):
        for seed in SEEDS:
            path = ROOT / "reports/thesis-experiments" / experiment / "runs" / f"{prefix}-seed{seed}-predictions.jsonl"
            hashes[f"{group}-seed{seed}"] = {"path": str(path), "sha256": _sha(path)}
    return hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    _update_protocol(root, "RETRIEVAL-PAIRED-V1", {
        "as_of": "2026-12-14",
        "input_artifacts": {
            "rag_manifest": _sha(ROOT / "data-thesis-rag/manifest.json"),
            "saved_actions": {arm: _sha(ROOT / "reports/thesis-experiments/RAG-E2E-V4/runs" / f"{arm}.jsonl")
                              for arm in ("always_retrieve", "always_skip", "oracle", "run3", "structure", "unfreeze")},
        },
    })
    checkpoint_hashes = {}
    for group, template in (("E2", "thesis-v4-e2-seed{seed}"),
                            ("E3_unfrozen", "thesis-v4-e3_unfrozen-seed{seed}")):
        for seed in SEEDS:
            checkpoint = ROOT / "checkpoints" / template.format(seed=seed)
            artifact = "factorized_model.safetensors" if group == "E2" else "model.safetensors"
            checkpoint_hashes[f"{group}-seed{seed}"] = {
                "path": str(checkpoint),
                "artifact": artifact,
                "sha256": _sha(checkpoint / artifact),
            }
    calibration_results = {}
    for group in ("E2", "UNFROZEN"):
        for seed in SEEDS:
            path = ROOT / "reports/thesis-experiments" / f"DEV-CALIBRATION-{group}-SEED{seed}-V3/result.json"
            calibration_results[f"{group}-seed{seed}"] = _sha(path)
    _update_protocol(root, "ENSEMBLE-V1", {
        "as_of": "2026-12-14",
        "input_artifacts": {
            "calibration_jsonl": _sha(ROOT / "data-v4/calibration.jsonl"),
            "rag_manifest": _sha(ROOT / "data-thesis-rag/manifest.json"),
            "checkpoints": checkpoint_hashes,
            "single_calibration_results": calibration_results,
            "validation_predictions": validation_prediction_hashes(),
        },
    })
    _update_protocol(root, "WEAK-OVERLAP-V2", {
        "as_of": "2026-12-14",
        "input_artifacts": {
            "weak_overlap_manifest": _sha(ROOT / "data-weak-overlap-v2/manifest.json"),
        },
    })
    experiments = sorted(path.name for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    for experiment in experiments:
        refresh_manifest(root / experiment)
    protocol = {"experiment": "INPUT-FREEZE-V1", "frozen_experiments": [
        "RETRIEVAL-PAIRED-V1", "ENSEMBLE-V1", "WEAK-OVERLAP-V2"], "test_used": False}
    result = {"status": "completed", "frozen_experiments": protocol["frozen_experiments"],
              "recursive_manifest_directories": len(experiments), "result_values_changed": False, "test_used": False}
    conclusion = {
        "summary": f"关键输入已冻结，{len(experiments)} 个实验目录的 manifest 已递归覆盖全部明细文件；result 数值未改变。",
        "evidence_scope": "paired retrieval 的数据与六臂动作、ensemble 的校准/路由/单臂校准输入、weak V2 数据与 as_of，以及全部当前实验输出。",
        "decision": "后续完整性报告区分核心四件套与递归明细/关键输入哈希，复现前先验证输入身份。",
        "limitations": "哈希证明当前文件身份，不能证明历史执行过程或人工语义正确性；旧实验协议的覆盖范围仍需逐项检查。",
    }
    command = (f"PYTHONPATH=src .venv/bin/python scripts/freeze_thesis_research_inputs.py "
               f"--root {root} --output {replay_output(output)}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    refresh_manifest(output)
    print(json.dumps({"output": str(output), "recursive_manifest_directories": len(experiments)}))


if __name__ == "__main__":
    main()
