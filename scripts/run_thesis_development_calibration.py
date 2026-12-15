"""Run cross-fitted development calibration and save its research conclusion."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

from enterprise_router.runtime import (
    checkpoint_artifact_hashes, encode_rows, load_agent, load_questions, raw_logits, read_rows,
)
from enterprise_router.thesis_calibration import cross_fitted_calibration
from enterprise_router.thesis_evidence import install_reserved_input_guard, replay_output, write_experiment


def _identity(checkpoint):
    checkpoint = Path(checkpoint)
    if (checkpoint / "router_config.json").is_file():
        return {
            "format": "factorized",
            "router_config_sha256": hashlib.sha256((checkpoint / "router_config.json").read_bytes()).hexdigest(),
            "factorized_model_sha256": hashlib.sha256((checkpoint / "factorized_model.safetensors").read_bytes()).hexdigest(),
        }
    return {"format": "laya", "artifacts": checkpoint_artifact_hashes(checkpoint)}


def _predict_logits(checkpoint, rows, device):
    import torch

    if (Path(checkpoint) / "router_config.json").is_file():
        from enterprise_router.factorized import factorized_log_probabilities, load_factorized_checkpoint
        from enterprise_router.train_factorized import raw_factorized_logits

        agent = load_agent("checkpoints/run-3", device)
        questions = load_questions("checkpoints/run-3/schema.json")
        items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
        model, _, _ = load_factorized_checkpoint(checkpoint, device)
        clear, knowledge = raw_factorized_logits(model, agent, items, 4)
        logits = factorized_log_probabilities(clear, knowledge)
        del model, clear, knowledge
    else:
        agent = load_agent(checkpoint, device)
        questions = load_questions(Path(checkpoint) / "schema.json")
        items = encode_rows(agent, questions, rows, agent.cfg["max_len"], agent.cfg["head_max_len"])
        logits, _ = raw_logits(agent, items)
    del agent
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return logits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data-v4")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    blocked_inputs = install_reserved_input_guard()
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    before = _identity(args.checkpoint)
    rows = read_rows(Path(args.data_dir) / "calibration.jsonl", "calibration")
    logits = _predict_logits(args.checkpoint, rows, args.device)
    calibration = cross_fitted_calibration(logits, rows)
    after = _identity(args.checkpoint)
    if before != after:
        raise RuntimeError("Checkpoint changed during development calibration")
    protocol = {"experiment": "DEV-CALIBRATION", "checkpoint": args.checkpoint,
                "device": args.device, "precision": "fp32", "rows": len(rows),
                "final_deployment_policy": False, "test_used": False}
    result = {"status": "completed", "calibration": calibration, "checkpoint_identity_before": before,
              "checkpoint_identity_after": after, "blocked_file_accesses": blocked_inputs, "test_used": False}
    raw = calibration["raw_probabilities"]
    scaled = calibration["cross_fitted_temperature"]
    raw_actions = calibration["cross_fitted_raw_thresholds"]
    scaled_actions = calibration["cross_fitted_scaled_thresholds"]
    failed_gates = sum(not item["passed"] for item in scaled_actions["gate_results"].values())
    conclusion = {
        "summary": (f"开发交叉拟合完成：NLL {raw['nll']:.4f}→{scaled['nll']:.4f}，"
                    f"ECE {raw['top_label_ece']:.4f}→{scaled['top_label_ece']:.4f}；"
                    f"温度后策略正确 {scaled_actions['correct']}/{len(rows)}，"
                    f"abstain {scaled_actions['abstained']}，未通过门槛 {failed_gates} 项。"),
        "evidence_scope": f"v4 calibration {len(rows)} 条、场景家族交叉拟合、{args.device} FP32；未读取测试。",
        "decision": "仅保留开发风险—覆盖诊断，不生成最终部署阈值；根据失败类型继续优化表征与数据。",
        "limitations": "折内温度和阈值存在开发选择偏差，概率改善不等于动作改善或真实企业风险保证。",
    }
    command = (f"PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
               f"scripts/run_thesis_development_calibration.py --checkpoint {args.checkpoint} "
               f"--data-dir {args.data_dir} --device {args.device} --output {replay_output(output)}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    print(json.dumps({"output": str(output), "nll_before": raw["nll"], "nll_after": scaled["nll"],
                      "failed_gates": failed_gates}))


if __name__ == "__main__":
    main()
