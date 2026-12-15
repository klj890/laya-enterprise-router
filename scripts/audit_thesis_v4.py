"""Audit v4 and save the required data-study conclusion."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.dataset_v4 import audit_rows
from enterprise_router.runtime import read_rows
from enterprise_router.thesis_evidence import replay_output, write_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New result.json inside the experiment directory")
    args = parser.parse_args(argv)
    data_dir = args.data_dir.resolve()
    output = args.output.resolve()
    partitions = {split: read_rows(data_dir / f"{split}.jsonl", split)
                  for split in ("train", "validation", "calibration")}
    result = audit_rows(partitions)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    result["data_files_sha256"] = {
        split: hashlib.sha256((data_dir / f"{split}.jsonl").read_bytes()).hexdigest()
        for split in partitions
    }
    protocol = {
        "experiment": "V4-DATA",
        "scope": "synthetic counterfactual train/validation/calibration only",
        "manifest": manifest,
        "checks": ["family isolation", "same-final-turn actions", "irrelevant keep", "surface baselines", "reserved inputs"],
    }
    punctuation = result["shortcut_baselines"]["final_punctuation"]["family_four_fold_accuracy"]
    roles = result["shortcut_baselines"]["role_sequence"]["family_four_fold_accuracy"]
    conclusion = {
        "summary": (
            f"v4 共 560 个家族、2,240 条请求；每个家族包含同末轮三种历史动作和一个干扰保持项。"
            f"训练家族四折末轮标点基线为 {punctuation:.2%}，角色序列基线为 {roles:.2%}。"
        ),
        "evidence_scope": "确定性结构审计和表面特征基线仅覆盖 AI 合成 v4 开发分区，未读取任何测试或旧压力集。",
        "decision": "允许进入 E1/E2 多种子结构比较；保留人工复核与后续独立措辞确认作为必要限制。",
        "limitations": (
            "全部场景仍为模板辅助合成，业务主题、历史写法与动作定义可能继续产生语义捷径；"
            "560 个家族均为 pending_human，尚无独立人工语义验收或真实企业外部有效性。"
        ),
    }
    replay_data = replay_output(data_dir)
    data_command = f"PYTHONPATH=src .venv/bin/python scripts/build_thesis_v4.py --output {replay_data}"
    audit_command = (f"PYTHONPATH=src .venv/bin/python scripts/audit_thesis_v4.py --data-dir {replay_data} "
                     f"--output {replay_output(output.parent) / output.name}")
    write_experiment(output.parent.parent, output.parent.name, protocol, result, conclusion,
                     f"{data_command}\n{audit_command}")
    print(json.dumps({"output": str(output), "families": result["counterfactual"]["families"],
                      "punctuation_baseline": punctuation, "role_baseline": roles}))


if __name__ == "__main__":
    main()
