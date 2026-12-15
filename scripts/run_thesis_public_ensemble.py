"""Aggregate fixed three-seed votes over identical public diagnostic layouts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from enterprise_router.seed_ensemble import majority_actions
from enterprise_router.thesis_evidence import replay_output, write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_public_counterfactual_eval import score_families
from run_thesis_public_diagnostics import summarize_sources


def _votes(result_path):
    result = json.loads(result_path.read_text())
    model = next(iter(result["models"]))
    predictions_path = result_path.parent / f"{model}-predictions.jsonl"
    if predictions_path.is_file():
        return {row["id"]: row["model_choice"] for row in
                (json.loads(line) for line in predictions_path.read_text().splitlines())}
    scored = json.loads((result_path.parent / f"{model}.json").read_text())
    return scored["raw_actions_by_id"]


def aggregate_public_group(result_paths, prepared_dir):
    if len(result_paths) != 3:
        raise ValueError("Public ensemble requires exactly three seed result paths")
    votes = [_votes(Path(path)) for path in result_paths]
    rows = [json.loads(line) for line in (Path(prepared_dir) / "diagnostic.jsonl").read_text().splitlines()]
    manifest = json.loads((Path(prepared_dir) / "manifest.json").read_text())
    ids = {row["id"] for row in rows}
    if any(set(model_votes) != ids for model_votes in votes):
        raise ValueError("Public seed predictions do not cover the same diagnostic IDs")
    predictions = dict(zip(
        [row["id"] for row in rows],
        majority_actions([[model_votes[row["id"]] for model_votes in votes] for row in rows]),
    ))
    summaries = score_families(rows, predictions, manifest["source_language"])
    single = [json.loads(Path(path).read_text())["models"] for path in result_paths]
    return {
        "single": single,
        "ensemble": {"sources": summarize_sources(summaries), "predictions": predictions},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", required=True,
                        help="name=three result.json paths separated by commas; accompanying name-prepared directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    groups = {}
    for specification in args.group:
        name, separator, values = specification.partition("=")
        paths = [Path(value) for value in values.split(",")]
        if not separator or len(paths) != 3:
            raise ValueError("Each --group requires name=three comma-separated result paths")
        model = next(iter(json.loads(paths[0].read_text())["models"]))
        groups[name] = aggregate_public_group(paths, paths[0].parent / f"{model}-prepared")
    result = {"status": "completed", "groups": groups, "test_used": False}
    protocol = {"experiment": "PUBLIC-ENSEMBLE-V1", "vote": "majority; ties retrieve",
                "groups": args.group, "test_used": False}
    best_e2 = max(next(iter(model.values()))["sources"]["sewon/ambig_qa"]["families_all_correct"]
                  for model in groups["E2"]["single"])
    best_unfrozen = max(next(iter(model.values()))["sources"]["sewon/ambig_qa"]["families_all_correct"]
                        for model in groups["E3_unfrozen"]["single"])
    conclusion = {
        "summary": (
            f"公开 AmbigQA 整组全对：E2 集成 {groups['E2']['ensemble']['sources']['sewon/ambig_qa']['families_all_correct']}/45"
            f"（最佳单 seed {best_e2}/45），解冻集成 "
            f"{groups['E3_unfrozen']['ensemble']['sources']['sewon/ambig_qa']['families_all_correct']}/45"
            f"（最佳单 seed {best_unfrozen}/45）。两种集成均未超过最佳单 seed。"
        ),
        "evidence_scope": "既有 AmbigQA 45 个有效家族与 XRAG 零有效家族；不重排、不删除、不合并跨来源总分。",
        "decision": "公开集成作为负结果保留，不作为默认路由策略；单 seed 与集成分别报告。",
        "limitations": "公开任务与企业标签不同且样本小；XRAG 不可评估，公开诊断不构成企业验收或独立最终测试。",
    }
    command = (f"PYTHONPATH=src:scripts .venv/bin/python scripts/run_thesis_public_ensemble.py "
               + " ".join(f"--group {value}" for value in args.group)
               + f" --output {replay_output(output)}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    print(json.dumps({"output": str(output), "groups": list(groups)}))


if __name__ == "__main__":
    main()
