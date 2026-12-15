"""Prepare and score pinned XRAG/AmbigQA diagnostics without pooling sources."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from enterprise_router.thesis_evidence import replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def assert_unique_source_ids(records):
    ids = [str(row.get("id")) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate public source ID")


def audit_conversion_accounting(stat):
    accounted = stat["families"] + sum(stat.get("dropped", {}).values())
    if accounted != stat["input_rows"]:
        raise ValueError(f"Conversion accounting mismatch: {accounted} != {stat['input_rows']}")


def summarize_source(stat):
    if not stat["families"]:
        return {**stat, "status": "not_evaluable", "all_correct_rate": None}
    return {**stat, "status": "ok"}


def summarize_sources(stats):
    return {stat["source"]: summarize_source(stat) for stat in stats}


def requires_prediction_adapter(checkpoint):
    return (Path(checkpoint) / "router_config.json").is_file()


def layout_checkpoint(checkpoint):
    return "checkpoints/run-3" if requires_prediction_adapter(checkpoint) else checkpoint


def model_workspaces(staging, names):
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    return {name: Path(staging) / f"{name}-prepared" for name in names}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True,
                        help="name=checkpoint; repeat for run3, structure and unfreeze candidates")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    source_manifest = manifest["sources"]
    staging = output.with_name(f".{output.name}-staging")
    if staging.exists():
        parser.error("Staging directory already exists")
    specifications = []
    for specification in args.model:
        name, separator, checkpoint = specification.partition("=")
        if not separator or not name or not checkpoint:
            raise ValueError("Each --model must be name=checkpoint")
        specifications.append((name, checkpoint))
    workspaces = model_workspaces(staging, [name for name, _ in specifications])
    environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    results = {}
    prepared_manifests = {}
    for name, checkpoint in specifications:
        prepared = workspaces[name]
        prepare = [sys.executable, str(ROOT / "scripts/prepare_public_counterfactual_eval.py"), "prepare",
                   "--checkpoint", layout_checkpoint(checkpoint)]
        for source in ("xrag", "ambigqa"):
            metadata = source_manifest[source]
            prepare.extend((f"--{source}-jsonl", str(args.data_dir / f"{source}.jsonl"),
                            f"--{source}-revision", metadata["revision"]))
        prepare.extend(("--output", str(prepared)))
        subprocess.run(prepare, cwd=ROOT, env=environment, check=True)
        prepared_manifest = json.loads((prepared / "manifest.json").read_text())
        for stat in prepared_manifest["source_language"]:
            audit_conversion_accounting(stat)
        prepared_manifests[name] = prepared_manifest
        report = staging / f"{name}.json"
        if requires_prediction_adapter(checkpoint):
            from scripts.run_thesis_rag_evaluation import _predict_actions

            rows = [json.loads(line) for line in (prepared / "diagnostic.jsonl").read_text().splitlines()]
            actions, _ = _predict_actions(checkpoint, rows, args.device)
            predictions = staging / f"{name}-predictions.jsonl"
            with predictions.open("w", encoding="utf-8") as stream:
                for row, action in zip(rows, actions, strict=True):
                    stream.write(json.dumps({"id": row["id"], "model_choice": action}, ensure_ascii=False) + "\n")
            score_command = [sys.executable, str(ROOT / "scripts/prepare_public_counterfactual_eval.py"), "score",
                             "--data-dir", str(prepared), "--predictions", str(predictions),
                             "--output", str(report)]
        else:
            score_command = [sys.executable, str(ROOT / "scripts/prepare_public_counterfactual_eval.py"), "score",
                             "--data-dir", str(prepared), "--model", checkpoint, "--device", args.device,
                             "--output", str(report)]
        subprocess.run(score_command, cwd=ROOT, env=environment, check=True)
        payload = json.loads(report.read_text())
        results[name] = {
            "sources": summarize_sources(payload["source_language"]),
            "prediction_evidence": payload["prediction_evidence"],
            "adapter": "factorized_predictions" if requires_prediction_adapter(checkpoint) else "laya_agent",
        }
    protocol = {"experiment": "PUBLIC-DIAGNOSTICS", "scope": "public capability proxies only",
                "source_manifest": source_manifest, "prepared_manifests": prepared_manifests,
                "models": args.model, "device": args.device, "test_used": False}
    result = {"status": "completed", "models": results, "enterprise_acceptance": False, "test_used": False}
    first_manifest = next(iter(prepared_manifests.values()))
    counts = {stat["source"]: stat["families"] for stat in first_manifest["source_language"]}
    conclusion = {
        "summary": "公开诊断已完成，每个模型独立准备布局并保存逐角色及整组指标；有效家族为 " + json.dumps(counts),
        "evidence_scope": "XRAG 仅诊断指定公开资料充分性，AmbigQA 仅诊断单解读澄清；不是企业验收。",
        "decision": "将公开结果作为外部能力诊断保留，不用于训练、阈值选择或合并总分。",
        "limitations": "公开来源、语言、任务约定和企业三路标签不同，转换淘汰及基础模型训练污染均限制外推。",
    }
    reproduce = (f"PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
                 f"scripts/run_thesis_public_diagnostics.py --data-dir {args.data_dir} "
                 f"--device {args.device} --output {replay_output(output)} "
                 + " ".join(f"--model {value}" for value in args.model))
    write_experiment(output.parent, output.name, protocol, result, conclusion, reproduce)
    for name, _ in specifications:
        shutil.move(str(workspaces[name]), str(output / f"{name}-prepared"))
        shutil.move(str(staging / f"{name}.json"), str(output / f"{name}.json"))
        predictions = staging / f"{name}-predictions.jsonl"
        if predictions.is_file():
            shutil.move(str(predictions), str(output / predictions.name))
    staging.rmdir()
    print(json.dumps({"output": str(output), "families": counts}))


if __name__ == "__main__":
    main()
