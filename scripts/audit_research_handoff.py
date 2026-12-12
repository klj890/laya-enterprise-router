"""Verify that the local research handoff matches the recorded data and weights."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
import re
from time import perf_counter

from enterprise_router.runtime import checkpoint_artifact_hashes, load_deployment_policy, load_questions


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EVIDENCE = REPORTS / "evidence"
REBUILD = EVIDENCE / "e3-mps-rebuild-2026-11-29"
PANEL = ROOT / "data/candidate-router-v1/candidate-target-development-v1"
HANDOFF_FILES = (
    "README.md", "requirements.lock.txt", "schema.json", "docs/plans/2026-09-28-rag-routing-precision.md",
    "docs/plans/2026-09-29-candidate-router-experiment-matrix.md",
    "reports/model-card-v3.md", "reports/data-v3-card.md", "reports/evaluation-protocol-v3.json",
    "reports/thesis-research-summary.md", "reports/validation-implementation-2026-11-29.md",
    "reports/evidence/research-paired-comparisons-2026-11-29.json",
    "reports/evidence/gliner-external-baseline-development-2026-11-29.json",
    "reports/evidence/rag-development-calibration-2026-11-29.json",
    "reports/evidence/short-fallback-budget-development-2026-11-29.json",
    "reports/evidence/long-candidate-complementarity-development-2026-11-29.json",
    "reports/evidence/long-evaluation-support-development-2026-11-29.json",
    "reports/evidence/candidate-serial-frontier-development-2026-11-29.json",
    "reports/evidence/candidate-target-prompt-preflight-2026-11-29.json",
    "reports/evidence/research-development-regression-2026-11-29.json",
    "scripts/audit_research_handoff.py", "scripts/audit_research_comparisons.py", "scripts/rebuild_e3_candidates.sh",
    "scripts/transfer_checkpoint.py", "scripts/validate_short_candidates.py", "scripts/validate_long_route.py",
    "scripts/run_gliner_external_baseline.sh", "scripts/validate_gliner_external_baseline.py",
    "scripts/validate_rag_development_calibration.py", "scripts/audit_candidate_serial_frontier.py",
    "scripts/validate_short_fallback_budget.py",
    "scripts/audit_long_candidate_complementarity.py",
    "scripts/audit_long_evaluation_support.py",
    "scripts/prepare_candidate_target_development.py", "tests/test_candidate_target_development.py",
    "scripts/run_candidate_target_prompt_preflight.sh", "scripts/validate_candidate_target_prompt_capacity.py",
    "scripts/verify_research_development.py",
    "src/enterprise_router/candidate_matrix.py", "schemas/candidate-router/outcome.schema.json", "tests/test_candidate_matrix.py",
    "src/enterprise_router/runtime.py", "src/enterprise_router/serve.py", "src/enterprise_router/long_route.py",
    "src/enterprise_router/long_dispatch.py", "src/enterprise_router/replay_metrics.py",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def local_candidate_panel():
    path = PANEL / "manifest.json"
    manifest = read(path)
    manifest_digest = digest(path)
    preflight = read(EVIDENCE / "candidate-target-prompt-preflight-2026-11-29.json")
    for field, base in (("file_sha256", PANEL), ("contract_sha256", ROOT)):
        for name, expected in manifest[field].items():
            if digest(base / name) != expected:
                raise ValueError(f"Candidate synthetic panel drift: {name}")
    split = manifest["split_counts"]
    matrix = manifest["matrix"]
    if (split != {"train": 240, "validation": 60, "calibration-fit": 0, "calibration-cert": 0}
            or any(manifest[key] is not False for key in ("execution_ready", "training_ready"))
            or matrix["expected_slots"] != 1200 or matrix["recorded_slots"] != 0):
        raise ValueError("Candidate synthetic panel no longer identifies the request-only development snapshot")
    if preflight["panel_manifest_sha256"] != manifest_digest or preflight["request_count"] != sum(split.values()):
        raise ValueError("Qwen tokenizer preflight used a different synthetic development snapshot")
    return {"manifest": path.relative_to(ROOT).as_posix(), "sha256": manifest_digest, "split_counts": split,
            "verified_data_files": len(manifest["file_sha256"]), "planned_outcome_slots": matrix["expected_slots"],
            "recorded_outcome_slots": matrix["recorded_slots"]}


def frozen_inputs():
    manifest = read(REPORTS / "freeze-manifest-v3-data.json")["entries"]
    entries = {row["path"]: row for row in manifest}
    if len(entries) != len(manifest):
        raise ValueError("Duplicate path in the data freeze manifest")
    files = {}
    for name in ("data-v3", "data-v3-long"):
        local_manifest = read(ROOT / name / "manifest.json")
        if local_manifest["synthetic"] is not True:
            raise ValueError(f"Expected synthetic data: {name}")
        for split in ("train", "validation"):
            relative = f"{name}/{split}.jsonl"
            path = ROOT / relative
            expected = entries[relative]
            actual = digest(path)
            if actual != expected["sha256"] or actual != local_manifest["sha256"][split] or path.stat().st_size != expected["bytes"]:
                raise ValueError(f"Frozen data drift: {relative}")
            files[relative] = {"sha256": actual, "rows": local_manifest["counts"][split], "bytes": expected["bytes"]}
    return files


def local_checkpoint():
    target = ROOT / "checkpoints/run-3"
    final = ROOT / "checkpoints/final"
    if not final.is_symlink() or final.resolve() != target.resolve():
        raise ValueError("Expected the current research entry to resolve to run-3")
    record = read(EVIDENCE / "run3-identity-bound-development-gates-2026-11-29.json")["checkpoint_identity"]
    actual = checkpoint_artifact_hashes(target)
    if actual is None or record["status"] != "hashes_match" or actual != record["sha256"]:
        raise ValueError("Local run-3 weights or required sidecars differ from the archived evaluation")
    policy_digest = digest(target / "policy.json")
    manifest = read(REPORTS / "freeze-manifest-v3.json")["entries"]
    policies = [entry["sha256"] for entry in manifest if entry["path"] == "checkpoints/run-3/policy.json"]
    policy = load_deployment_policy(target / "policy.json")
    schema = load_questions(target / "schema.json")
    if policies != [policy_digest] or policy["enabled"] is not False:
        raise ValueError("The current run-3 policy is not the recorded conservative policy")
    return {"final_resolves_to": "checkpoints/run-3", "artifact_sha256": actual, "policy_sha256": policy_digest,
            "criteria_order": schema["rag_action"]["criteria"], "automatic_skip": policy["enabled"]}


def archived_candidate(local_e3, current_artifacts):
    name = "e3-v3-seed73-rebuild"
    sums = [line.split() for line in (REBUILD / "checkpoints.sha256").read_text().splitlines()]
    rebuilt, = [value for value, path in sums if path == f"{name}/model.safetensors"]
    remote, remote_path = (REBUILD / "e3-remote-sha256.txt").read_text().split()
    smoke = read(REBUILD / "e3-vm-cpu-smoke.json")
    verify = read(REBUILD / f"{name}-verification.json")
    training = read(REBUILD / f"{name}-training-metadata.json")
    if (not re.fullmatch(r"[a-f0-9]{64}", rebuilt) or rebuilt != remote or rebuilt != smoke["model_sha256"]
            or remote_path != f"checkpoints/{name}" or smoke["device"] != "cpu" or smoke["finite_logits"] is not True
            or training["arguments"]["seed"] != 73 or training["deployment_ready"] is not False
            or verify["deployment_blocked"] is not True
            or any(verify[key] is not False for key in ("calibration_used", "test_used", "challenge_used"))):
        raise ValueError("E3 rebuild and archival identity records disagree")
    result = {"checkpoint": name, "model_sha256": rebuilt, "archive_records": "rebuilt, remote verification and CPU smoke match",
              "remote_status": "historical records only", "local_candidate": "not checked",
              "optimizer_steps": verify["optimizer_steps"], "validation_nll": verify["recomputed_validation_nll"],
              "deployment_ready": training["deployment_ready"]}
    if local_e3 is not None:
        actual = checkpoint_artifact_hashes(local_e3)
        load_questions(local_e3 / "schema.json")
        restored_policy = read(local_e3 / "policy.json")
        metadata = read(local_e3 / "training_metadata.json")
        shared = {key: value for key, value in current_artifacts.items()
                  if key == "schema.json" or key.startswith(("tokenizer/", "encoder/"))}
        if (actual is None or actual["model.safetensors"] != rebuilt or metadata != training
                or any(actual.get(key) != value for key, value in shared.items())
                or restored_policy.get("deployment_ready") is not False):
            raise ValueError("Mounted E3 recovery does not match the documented candidate")
        result.update(local_candidate="verified recovered candidate", local_artifact_sha256=actual,
                      local_policy_sha256=digest(local_e3 / "policy.json"))
    return result


def smoke_run3(device):
    from validate_joint_dispatch_replay import checkpoint_smoke

    start = perf_counter()
    observed = checkpoint_smoke(ROOT / "checkpoints/run-3", device)
    expected = read(EVIDENCE / "joint-dispatch-development-2026-11-29.json")["real_checkpoint_route"]
    decisions = {key: observed[key] for key in ("raw_choices", "routed_actions")}
    if decisions != {key: expected[key] for key in decisions}:
        raise ValueError("The restored run-3 API decisions differ from the archived smoke")
    return {**decisions, "device": device, "precision": "fp32", "first_route_ms": observed["routing_ms"],
            "load_plus_smoke_seconds": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-checkpoint", type=Path, help="Verify an already-restored local E3 directory")
    parser.add_argument("--smoke-device", choices=("mps", "cpu"), help="Run the archived two-task run-3 API smoke")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    started = perf_counter()
    current = local_checkpoint()
    evidence = {"scope": "local file audit and historical checkpoint records", "host_architecture": platform.machine(),
                "frozen_inputs": frozen_inputs(), "run3": current,
                "e3": archived_candidate(args.e3_checkpoint, current["artifact_sha256"]),
                "candidate_synthetic_panel": local_candidate_panel(),
                "handoff_artifacts_sha256": {name: digest(ROOT / name) for name in HANDOFF_FILES}}
    evidence["file_audit_seconds"] = round(perf_counter() - started, 3)
    if args.smoke_device:
        evidence["local_api_smoke"] = smoke_run3(args.smoke_device)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
