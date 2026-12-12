"""Versioned 9B probe: reject early only on a necessary budget lower bound."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path

from . import public_screen_v5_budget_feasibility_9b as v5
from .public_benchmark_protocol import canonical, sha, strict_load
from .public_screen_runner import atomic_json, digest


VERSION = "public-screen-v5b-batch8-9b-budget-feasibility"
ROOT = Path(__file__).resolve().parents[2]
PREVIOUS_PLAN_SHA256 = "f289d88236a6970f8cd524cc857078a122044c271aca335e66c5dc0709203f82"
PREVIOUS_EVIDENCE_SHA256 = "08ef902c4c5f1916b76b422eb284694204577b9c072117a645f80a8f7e65889b"
ORIGINAL_BUDGET_GATE = v5.v4.budget_gate
ORIGINAL_VALIDATE_PLAN = v5.validate_plan
ORIGINAL_VERSION = v5.VERSION


def previous_attempt(directory: Path, dataset: Path, four_evidence: Path) -> dict:
    directory = Path(directory)
    if (directory.is_symlink() or {p.name for p in directory.iterdir()} !=
            {"plan.json", "feasibility.json"} or any(p.is_symlink() for p in directory.iterdir())):
        raise ValueError("previous 9B evidence artifacts drift")
    if (sha(directory / "plan.json") != PREVIOUS_PLAN_SHA256
            or sha(directory / "feasibility.json") != PREVIOUS_EVIDENCE_SHA256):
        raise ValueError("previous 9B evidence hash drift")
    plan = strict_load((directory / "plan.json").read_text())
    # The parent v5 execution temporarily carries the v5b version. Validate
    # the immutable prior plan under its own original version instead.
    active_version = v5.VERSION
    try:
        v5.VERSION = ORIGINAL_VERSION
        ORIGINAL_VALIDATE_PLAN(plan, dataset, four_evidence)
    finally:
        v5.VERSION = active_version
    run = strict_load((directory / "feasibility.json").read_text())
    if (run.get("status") != "stopped_early_infeasible"
            or run.get("quality_execution") is not False
            or run.get("paid_api_calls") != 0
            or run.get("plan_sha256") != digest(plan)
            or run.get("plan_file_sha256") != PREVIOUS_PLAN_SHA256
            or run.get("model_identity") != plan["model_identity"]
            or run.get("weight_sha256") != plan["weight_sha256"]
            or run.get("prerequisite_4b_evidence_hashes") != plan["prerequisite_4b_evidence_hashes"]
            or len(run.get("measurements", [])) != 2
            or type(run.get("wall_seconds")) not in (int, float)
            or not math.isfinite(run["wall_seconds"])
            or not 0 < run["wall_seconds"] <= 180):
        raise ValueError("previous 9B evidence state drift")
    for index, row in enumerate(run["measurements"]):
        v5.v4.validate_measurement(row, index)
    recomputed = ORIGINAL_BUDGET_GATE(run["measurements"], run["wall_seconds"], early=True)
    if (run.get("budget_gate") != "early_optimized_infeasible"
            or type(run.get("predicted_model_seconds")) not in (int, float)
            or not math.isfinite(run["predicted_model_seconds"])
            or not 0 <= recomputed["predicted_model_seconds"] - run["predicted_model_seconds"] <= 10):
        raise ValueError("previous 9B budget evidence drift")
    return {"plan_file_sha256": PREVIOUS_PLAN_SHA256,
            "feasibility_file_sha256": PREVIOUS_EVIDENCE_SHA256,
            "status": run["status"], "wall_seconds": run["wall_seconds"],
            "previous_early_predicted_seconds": run["predicted_model_seconds"],
            "new_protocol_is_separate_attempt": True}


def code_hashes() -> dict[str, str]:
    names = ("src/enterprise_router/public_screen_v5b_budget_feasibility_9b.py",
             "scripts/run_public_screen_v5b_budget_feasibility_9b.py")
    return {**v5.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset: Path, four_evidence: Path, previous_evidence: Path) -> dict:
    base = v5.specification(dataset, four_evidence)
    prior = previous_attempt(previous_evidence, dataset, four_evidence)
    return {**base, "version": VERSION, "code_hashes": code_hashes(),
            "previous_attempt": prior,
            "gate_formula": {**base["gate_formula"],
                             "early_reject": "spent+1.5*9728/r256+15+30>900; no third-probe reservation",
                             "final": "spent+1.5*9728/min(r256,r1024)+15+30<=900 and watchdog<=300",
                             "early_is_necessary_lower_bound": True},
            "budget": {**base["budget"], "previous_attempt_wall_not_in_900s_cap": True}}


def validate_plan(plan: dict, dataset: Path, four_evidence: Path,
                  previous_evidence: Path) -> None:
    if plan != specification(dataset, four_evidence, previous_evidence):
        raise ValueError("frozen v5b budget plan drift")


def budget_gate(measurements: list[dict], spent: float, *, early: bool = False) -> dict:
    gate = ORIGINAL_BUDGET_GATE(measurements, spent, early=early)
    if early:
        lower_bound = gate["predicted_model_seconds"] - 90
        gate.update({"predicted_model_seconds": lower_bound,
                     "budget_gate": "early_necessary_infeasible" if lower_bound > 900 else "pending_third_probe",
                     "execution_ready": False,
                     "early_is_necessary_lower_bound": True})
    return gate


@contextmanager
def _versioned_execution(previous_evidence: Path):
    original = v5.validate_plan, v5.VERSION, v5.v4.budget_gate
    try:
        v5.validate_plan = lambda plan, dataset, four: validate_plan(
            plan, dataset, four, previous_evidence)
        v5.VERSION = VERSION
        v5.v4.budget_gate = budget_gate
        yield
    finally:
        v5.validate_plan, v5.VERSION, v5.v4.budget_gate = original


def execute(dataset, plan_path, model_path, four_evidence, previous_evidence, output) -> dict:
    with _versioned_execution(Path(previous_evidence)):
        return v5.execute(dataset, plan_path, model_path, four_evidence, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--four-evidence", type=Path, required=True)
    parser.add_argument("--previous-evidence", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze_plan:
        if args.plan.exists():
            raise ValueError("plan already exists")
        result = specification(args.dataset, args.four_evidence, args.previous_evidence)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, result)
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires model-path and output")
        result = execute(args.dataset, args.plan, args.model_path, args.four_evidence,
                         args.previous_evidence, args.output)
    print(canonical(result))
