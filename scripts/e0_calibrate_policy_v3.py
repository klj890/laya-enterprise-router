"""Run E0: calibrate run-3 temperature and v3 policy without changing weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.policy_v3 import choose_confidence_policy, split_calibration_rows
from enterprise_router.runtime import (encode_rows, fit_temperature, load_agent,
                                       load_questions, probabilities, raw_logits, read_rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="checkpoints/run-3")
    parser.add_argument("--data-dir", default="data-v3")
    parser.add_argument("--output", default="reports/e0-policy-v3.json")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    checkpoint = Path(args.base_model).resolve()
    output = Path(args.output).resolve()
    source_paths = [checkpoint / name for name in
                    ("model.safetensors", "rl_agent_config.json", "schema.json", "policy.json")]
    before = {path.name: sha256(path) for path in source_paths}
    rows = read_rows(Path(args.data_dir) / "calibration.jsonl", "calibration")
    temperature_rows, policy_rows = split_calibration_rows(rows)
    questions = load_questions(checkpoint / "schema.json")
    agent = load_agent(checkpoint, args.device)
    max_len, head_max_len = agent.cfg["max_len"], agent.cfg["head_max_len"]
    temperature_items = encode_rows(agent, questions, temperature_rows, max_len, head_max_len)
    policy_items = encode_rows(agent, questions, policy_rows, max_len, head_max_len)
    temperature_logits, _ = raw_logits(agent, temperature_items, args.batch_size)
    temperature_labels = [item["label"] for item in temperature_items]
    temperature, temperature_report = fit_temperature(temperature_logits, temperature_labels)
    policy_logits, _ = raw_logits(agent, policy_items, args.batch_size)
    policy_labels = [item["label"] for item in policy_items]
    policy = choose_confidence_policy(probabilities(policy_logits, temperature).tolist(), policy_labels)
    after = {path.name: sha256(path) for path in source_paths}
    if before != after:
        raise RuntimeError("E0 modified source checkpoint")
    payload = {
        "experiment": "E0",
        "status": "frozen" if policy["status"] == "gate_passing" else "exploratory_failed_gates",
        "scope": "synthetic local calibration only; no test access and no production claim",
        "source_checkpoint": str(checkpoint),
        "source_sha256_before": before,
        "source_sha256_after": after,
        "weights_updated": False,
        "device": str(agent.device),
        "precision": "fp32",
        "data": {
            "calibration_path": str((Path(args.data_dir) / "calibration.jsonl").resolve()),
            "temperature_rows": len(temperature_rows),
            "policy_rows": len(policy_rows),
            "temperature_family_ids": sorted({row["scenario_family_id"] for row in temperature_rows}),
            "policy_family_ids": sorted({row["scenario_family_id"] for row in policy_rows}),
        },
        "temperature": temperature,
        "temperature_report": temperature_report,
        "policy": policy,
        "test_used": False,
        "validation_used": False,
        "deployment_ready": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "status": payload["status"],
                      "temperature": temperature, "device": str(agent.device)}))


if __name__ == "__main__":
    main()
