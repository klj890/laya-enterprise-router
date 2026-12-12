"""Versioned 9B quality completion paired to immutable v4b public screening.

This is a development-protocol revision, not a reinterpretation of the failed
v5b feasibility gate. Batch completion times are not online routing costs.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

from . import public_screen_v2_feasibility as v2
from . import public_screen_v3_feasibility as v3
from . import public_screen_v4_batch_feasibility as v4f
from . import public_screen_v4_batch_quality as v4
from . import public_screen_v4b_batch_quality as v4b
from . import public_screen_v5_budget_feasibility_9b as v5
from .public_benchmark_protocol import canonical, read_rows, sha, strict_load
from .public_screen_runner import (MODEL_IDENTITIES, REVISIONS, atomic_json, digest,
                                   model_identity, score_response, validate_model_identity)

ROOT = Path(__file__).resolve().parents[2]
VERSION = "paired-screen-next-v1-9b-quality"
GLOBAL_SECONDS = 900
GROUP_SECONDS = 300
V5B_PLAN_SHA256 = "540103b7c3f5ac8149a95351a22e46fb7009d6774d78fed3b669fbcaee8ff568"
V5B_RUN_SHA256 = "4e079c214cecf10a64fa6adb7761bad47e05339158bade9ce73db843a2cd2596"


def _v5b_failure(directory: Path, four_hashes: dict[str, str]) -> dict[str, str]:
    directory = Path(directory)
    if (directory.is_symlink() or {p.name for p in directory.iterdir()} !=
            {"plan.json", "feasibility.json"} or any(p.is_symlink() for p in directory.iterdir())
            or sha(directory / "plan.json") != V5B_PLAN_SHA256
            or sha(directory / "feasibility.json") != V5B_RUN_SHA256):
        raise ValueError("v5b failure evidence drift")
    plan = strict_load((directory / "plan.json").read_text())
    run = strict_load((directory / "feasibility.json").read_text())
    if (plan.get("model_revision") != REVISIONS["9b"]
            or plan.get("prerequisite_4b_evidence_hashes") != four_hashes
            or run.get("status") != "completed" or run.get("execution_ready") is not False
            or run.get("budget_gate") != "optimized_infeasible"
            or run.get("max_watchdog_seconds") != 306
            or run.get("plan_sha256") != digest(plan)
            or run.get("quality_execution") is not False):
        raise ValueError("v5b failed gate state drift")
    return {"plan.json": V5B_PLAN_SHA256, "feasibility.json": V5B_RUN_SHA256}


def code_hashes() -> dict[str, str]:
    names = ("src/enterprise_router/paired_screen_next.py",
             "scripts/run_paired_screen_next.py")
    return {**v4b.code_hashes(), **{name: sha(ROOT / name) for name in names}}


def specification(dataset: Path, four_evidence: Path, v5b_evidence: Path) -> dict:
    _, four_hashes = v5.prerequisite(four_evidence, dataset)
    failed_hashes = _v5b_failure(v5b_evidence, four_hashes)
    base = v4f.specification(dataset)
    groups = [{**group, "deadline_seconds": GROUP_SECONDS} for group in base["groups"]]
    if (len(groups) != 15 or sum(len(group["sequence_indices"]) for group in groups) != 120
            or base["model_revision"] != REVISIONS["4b"]):
        raise ValueError("original 120-request batch schedule drift")
    return {"version": VERSION, "candidate": "9b", "split": "screening_dev",
            "request_count": 120, "model_id": "Qwen/Qwen3.5-9B",
            "model_revision": REVISIONS["9b"], "model_identity": MODEL_IDENTITIES["9b"],
            "weight_sha256": v5.WEIGHT_SHA256, "precision": "bfloat16",
            "manifest_sha256": base["manifest_sha256"], "data_hashes": base["data_hashes"],
            "code_hashes": code_hashes(), "requests": base["requests"],
            "groups": groups, "engine": {**base["engine"], "model_architecture": "Qwen3.5-9B"},
            "generation": {**v4.specification(dataset, ROOT / "reports/evidence/public-screen-v4-batch8-4b-feasibility-v1")["generation"]},
            "constraint_audit": base["constraint_audit"],
            "prerequisite_4b_evidence_hashes": four_hashes,
            "superseded_v5b_failure_hashes": failed_hashes,
            "protocol_revision": "one bounded 9B quality attempt despite failed synthetic v5b 300s extrapolation; old v5b remains failed",
            "budget": {"global_seconds_including_preflight_and_load": GLOBAL_SECONDS,
                       "group_max_seconds": GROUP_SECONDS, "retry_count": 0,
                       "groups": 15},
            "quality_execution": True, "economic_evaluable": False,
            "paid_api_calls": 0}


def validate_plan(plan: dict, dataset: Path, four_evidence: Path, v5b_evidence: Path) -> None:
    if plan != specification(dataset, four_evidence, v5b_evidence):
        raise ValueError("paired-screen-next plan drift")


def _score_batch(payload: dict, group: dict, requests: list[dict],
                 verifiers: list[dict], caps: list[dict], dataset: Path) -> list[dict]:
    rows = v4._score_batch(payload, group, requests, verifiers, caps, dataset)
    for row in rows:
        row["candidate"] = "9b"
    return rows


def _runtime_valid(payload: dict, plan: dict) -> None:
    if (not isinstance(payload, dict) or payload.get("vllm") != v3.ENGINE_VERSION
            or payload.get("precision") != "bfloat16"
            or payload.get("sampler_environment") != "0"
            or type(payload.get("input_token_min")) is not int
            or type(payload.get("input_token_max")) is not int
            or not 0 < payload["input_token_min"] <= payload["input_token_max"] <= 4096):
        raise ValueError("9B runtime/input audit drift")
    v2.validate_runtime({k: value for k, value in payload.items()
                         if k not in ("vllm", "sampler_environment")},
                        {"constraint_audit": plan["constraint_audit"]})


def _terminate(process, group_ready: bool) -> None:
    if process.pid is None:
        return
    if group_ready:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.is_alive():
        process.terminate()
    process.join(timeout=5)
    if group_ready:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.is_alive():
        process.kill()
    if process.is_alive():
        process.join(timeout=5)


def execute(dataset, plan_path, model_path, four_evidence, v5b_evidence, output,
            *, context=None, clock=time.perf_counter) -> dict:
    started = clock()
    dataset, plan_path, model_path, four_evidence, v5b_evidence, output = map(
        Path, (dataset, plan_path, model_path, four_evidence, v5b_evidence, output))
    plan = strict_load(plan_path.read_text())
    validate_plan(plan, dataset, four_evidence, v5b_evidence)
    if plan_path.read_text() != json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + "\n":
        raise ValueError("9B plan serialization drift")
    identity = model_identity(model_path, REVISIONS["9b"])
    validate_model_identity(identity, "9b")
    weights = v5.weight_identity(model_path)
    if output.exists():
        raise ValueError("output already exists")
    output.mkdir(parents=True)
    requests = read_rows(dataset / "requests.jsonl")
    verifiers = read_rows(dataset / "verifiers.jsonl")
    if len(requests) != 120 or len(verifiers) != 120:
        raise ValueError("request/verifier count drift")
    result = {"version": VERSION, "status": "running", "attempted": 0, "completed": 0,
              "groups_completed": 0, "batch_walls": [], "runtime": None,
              "semantic_evaluable": False, "economic_evaluable": False,
              "paid_api_calls": 0, "plan_sha256": digest(plan), "plan_file_sha256": sha(plan_path),
              "model_identity": identity, "weight_sha256": weights,
              "manifest_sha256": plan["manifest_sha256"],
              "prerequisite_4b_evidence_hashes": plan["prerequisite_4b_evidence_hashes"],
              "superseded_v5b_failure_hashes": plan["superseded_v5b_failure_hashes"]}
    atomic_json(output / "plan.json", plan)
    v4._atomic_rows(output / "outcomes.jsonl", [])
    atomic_json(output / "run.json", result)
    context = context or mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=v4b._worker,
                              args=(child, str(model_path.resolve()), str(dataset.resolve()), plan))
    rows: list[dict] = []
    current = None
    group_started = None
    group_ready = False
    try:
        if clock() - started >= GLOBAL_SECONDS:
            result["status"] = "stopped_timeout"
            return result
        process.start()
        child.close()
        while True:
            remaining = GLOBAL_SECONDS - (clock() - started)
            if current is not None:
                remaining = min(remaining, GROUP_SECONDS - (clock() - group_started))
            if remaining <= 0 or not parent.poll(max(0, remaining)):
                result["status"] = "stopped_timeout"
                break
            try:
                kind, payload = parent.recv()
            except EOFError:
                kind, payload = "error", {"type": "WorkerExited", "message": "pipe closed"}
            if kind == "group_ready" and not group_ready:
                group_ready = True
            elif kind == "loaded" and group_ready and result["runtime"] is None:
                _runtime_valid(payload, plan)
                result["runtime"] = payload
            elif kind == "batch_start" and result["runtime"] is not None and current is None:
                if type(payload) is not int or payload != result["groups_completed"]:
                    raise ValueError("batch order drift")
                current, group_started = payload, clock()
                result["attempted"] += len(plan["groups"][current]["sequence_indices"])
            elif kind == "batch" and current is not None:
                group = plan["groups"][current]
                if clock() - group_started > GROUP_SECONDS:
                    raise ValueError("batch deadline exceeded")
                new_rows = _score_batch(payload, group, requests, verifiers,
                                        plan["requests"], dataset)
                rows.extend(new_rows)
                v4._atomic_rows(output / "outcomes.jsonl", rows)
                result["completed"] = len(rows)
                result["groups_completed"] += 1
                result["batch_walls"].append(payload["wall_seconds"])
                result["outcomes_sha256"] = sha(output / "outcomes.jsonl")
                current = None
            elif kind == "done" and current is None and len(rows) == 120:
                if clock() - started > GLOBAL_SECONDS:
                    raise ValueError("global 9B deadline exceeded")
                result["status"] = "completed"
                result["semantic_evaluable"] = all(not row["truncated"] for row in rows)
                result["pass_count"] = sum(row["pass"] for row in rows)
                break
            elif kind == "error":
                result["status"], result["error"] = "stopped_execution_error", payload
                break
            else:
                raise ValueError("worker protocol drift")
            atomic_json(output / "run.json", result)
    except Exception as exc:
        result["status"], result["error"] = "stopped_execution_error", {
            "type": type(exc).__name__, "message": str(exc)[:300]}
    finally:
        _terminate(process, group_ready)
        child.close()
        parent.close()
        result["wall_seconds"] = clock() - started
        result["outcomes_sha256"] = sha(output / "outcomes.jsonl")
        atomic_json(output / "run.json", result)
    return result


def load_evidence(directory: Path, dataset: Path, four_evidence: Path,
                  v5b_evidence: Path) -> tuple[dict, list[dict]]:
    directory = Path(directory)
    if (directory.is_symlink() or {p.name for p in directory.iterdir()} !=
            {"plan.json", "run.json", "outcomes.jsonl"}
            or any(p.is_symlink() for p in directory.iterdir())):
        raise ValueError("9B evidence artifact drift")
    plan = strict_load((directory / "plan.json").read_text())
    validate_plan(plan, dataset, four_evidence, v5b_evidence)
    run = strict_load((directory / "run.json").read_text())
    rows = read_rows(directory / "outcomes.jsonl")
    requests = read_rows(Path(dataset) / "requests.jsonl")
    verifiers = read_rows(Path(dataset) / "verifiers.jsonl")
    if (run.get("version") != VERSION or run.get("status") != "completed"
            or run.get("attempted") != 120 or run.get("completed") != 120
            or run.get("groups_completed") != 15 or len(rows) != 120
            or run.get("paid_api_calls") != 0 or run.get("economic_evaluable") is not False
            or run.get("plan_sha256") != digest(plan)
            or run.get("plan_file_sha256") != sha(directory / "plan.json")
            or run.get("outcomes_sha256") != sha(directory / "outcomes.jsonl")
            or run.get("model_identity") != plan["model_identity"]
            or run.get("weight_sha256") != plan["weight_sha256"]
            or run.get("prerequisite_4b_evidence_hashes") != plan["prerequisite_4b_evidence_hashes"]
            or run.get("superseded_v5b_failure_hashes") != plan["superseded_v5b_failure_hashes"]
            or type(run.get("wall_seconds")) not in (int, float)
            or not 0 < run["wall_seconds"] <= GLOBAL_SECONDS
            or len(run.get("batch_walls", [])) != 15):
        raise ValueError("incomplete/corrupt 9B evidence")
    _runtime_valid(run.get("runtime"), plan)
    ordered = {row["sequence_index"]: row for row in rows
               if type(row.get("sequence_index")) is int}
    if len(ordered) != 120 or set(ordered) != set(range(120)):
        raise ValueError("duplicate/missing 9B result")
    for group in plan["groups"]:
        wall = run["batch_walls"][group["index"]]
        if type(wall) not in (int, float) or not math.isfinite(wall) or not 0 < wall <= GROUP_SECONDS:
            raise ValueError("9B batch wall drift")
        for i in group["sequence_indices"]:
            row, request = ordered[i], requests[i]
            score = score_response(verifiers[i], row.get("response"), dataset,
                                   status=row.get("status"), truncated=row.get("truncated"))
            if (row.get("sequence_index") != i
                    or row.get("request_id") != request["request_id"]
                    or row.get("request_sha256") != digest(request)
                    or row.get("source_id") != request["source_id"]
                    or row.get("family_id") != request["family_id"]
                    or row.get("candidate") != "9b" or row.get("split") != "screening_dev"
                    or row.get("repeat_id") != 0 or row.get("status") != "succeeded"
                    or type(row.get("response")) is not str or row.get("error_type") is not None
                    or row.get("finish_reason") not in ("stop", "length")
                    or row.get("truncated") != (row["finish_reason"] == "length")
                    or row.get("timing") != {"batch_index": group["index"],
                                             "batch_completion_ms": wall * 1000,
                                             "scope": "batch completion latency; not serial cost savings"}
                    or type(row.get("usage")) is not dict
                    or type(row["usage"].get("input_tokens")) is not int
                    or not 0 < row["usage"]["input_tokens"] <= 4096
                    or type(row["usage"].get("output_tokens")) is not int
                    or not 0 <= row["usage"]["output_tokens"] <= plan["requests"][i]["max_new_tokens"]
                    or any(row.get(key) != value for key, value in score.items())):
                raise ValueError("9B response/score drift")
    if (run.get("pass_count") != sum(row["pass"] for row in rows)
            or run.get("semantic_evaluable") != all(not row["truncated"] for row in rows)):
        raise ValueError("9B summary drift")
    return run, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--four-evidence", type=Path, required=True)
    parser.add_argument("--v5b-evidence", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze_plan:
        if args.plan.exists():
            raise ValueError("plan already exists")
        result = specification(args.dataset, args.four_evidence, args.v5b_evidence)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.plan, result)
    else:
        if args.model_path is None or args.output is None:
            parser.error("execution requires --model-path and --output")
        result = execute(args.dataset, args.plan, args.model_path, args.four_evidence,
                         args.v5b_evidence, args.output)
    print(canonical(result))
