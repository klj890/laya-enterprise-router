"""Freeze the development-only thesis optimization protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from enterprise_router.thesis_evidence import write_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--v3-manifest", default=Path("data-v3/manifest.json"), type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    manifest = json.loads(args.v3_manifest.read_text(encoding="utf-8"))
    protocol = {
        "version": 1,
        "scope": "synthetic development optimization; final short test remains sealed",
        "labels": ["retrieve", "skip", "clarify"],
        "v4": {
            "families": {"train": 400, "validation": 80, "calibration": 80},
            "rows": {"train": 1600, "validation": 320, "calibration": 320},
            "domain_families_per_split": {"technical": .25, "operations": .25, "business": .25, "administrative": .25},
            "variants_per_family": ["history_retrieve", "history_skip", "history_clarify", "irrelevant_keep"],
            "test_created": False,
        },
        "model_comparison": {
            "experiments": ["E1", "E2", "E3_frozen", "E3_unfrozen"],
            "seeds": [42, 17, 73],
            "paired_steps": 900,
            "batch_size": 4,
            "accumulation": 4,
            "max_len": 256,
            "head_max_len": 128,
            "learning_rate": .00005,
            "precision": "fp32",
            "selection": "request-weighted validation NLL at temperature one",
        },
        "risk_thresholds": POLICY_THRESHOLDS,
        "development_calibration": {
            "cross_fitted": True,
            "final_deployment_policy": False,
            "metrics": ["nll", "multiclass_brier", "top_label_ece", "risk_coverage"],
        },
        "prohibited_training_inputs": [
            "test/challenge partitions",
            "scripts/free_dialogue_cases.py",
            "R162 and prior pressure panels",
            "public diagnostic rows",
        ],
        "stop_rules": [
            "save a conclusion for every completed, failed or blocked experiment",
            "do not open the final short test during optimization",
            "do not tune on public diagnostics or RAG evaluation rows",
            "report unmet gates and keep the default run-3 checkpoint",
        ],
        "test_access": {
            "data-v3/test.jsonl": {
                "status": "sealed",
                "sha256": manifest["sha256"]["test"],
                "source": "data-v3/manifest.json; test content not read",
            }
        },
    }
    result = {
        "status": "completed",
        "protocol_version": 1,
        "test_used": False,
        "final_calibration": False,
        "next_experiment": "V4-DATA",
    }
    conclusion = {
        "summary": "已冻结 v4 数据规模、三种子结构比较、E3 同起点 900 步配对和开发校准协议。",
        "evidence_scope": "仅覆盖实验设计与数据访问边界；尚未产生 v4 数据或新模型结果。",
        "decision": "允许进入 V4-DATA；短测试继续封存，所有后续实验必须保存研究结论。",
        "limitations": "协议本身不证明数据有效性、模型收益、人工标注质量或企业外部有效性。",
    }
    command = f"PYTHONPATH=src .venv/bin/python scripts/freeze_thesis_optimization_protocol.py --output {output}"
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    print(json.dumps({"output": str(output), "status": result["status"], "test_used": False}))


if __name__ == "__main__":
    main()
