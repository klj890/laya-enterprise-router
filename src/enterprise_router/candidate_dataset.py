"""Offline source adapters; never reads legacy test/challenge or runs models."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
import subprocess

from .candidate_data import SPLITS, audit_requests, connected_groups, group_digest


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_revision(path):
    location = Path(path)
    cwd = location if location.is_dir() else location.parent
    result = subprocess.run(["git", "-C", str(cwd), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and len(revision) == 40 else None


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def request(source, identity, family, state, language, task_type, **relations):
    return {"request_id": f"{source}:{identity}", "source_id": source, "family_id": family,
            "conversation_id": None, "document_id": None, "repo_id": None,
            "source_group_id": family, "split": "train", "language": language,
            "task_type": task_type, "state": state, **relations}


def copy_relations(row, original, source):
    for field in ("conversation_id", "document_id", "repo_id", "source_group_id"):
        if original.get(field):
            row[field] = source + ":" + str(original[field])


def import_v3(directory):
    rows, provenance, inputs = [], [], []
    for split in ("train", "validation", "calibration"):
        path = Path(directory) / f"{split}.jsonl"
        inputs.append({"source_id": "data-v3", "logical_path": f"data-v3/{split}.jsonl", "sha256": file_hash(path)})
        for original in read_jsonl(path):
            if original.get("split", split) != split:
                raise ValueError("legacy split disagrees with filename")
            family = "data-v3:" + str(original.get("scenario_family_id") or original["group_id"])
            row = request("data-v3", original["id"], family, original["state"], "zh", original.get("domain", "unknown"))
            copy_relations(row, original, "data-v3")
            row["split"] = split
            rows.append(row)
            provenance.append({"request_id": row["request_id"], "original_split": split,
                               "original_record": original})
    return rows, provenance, inputs


def import_ifeval(path):
    rows, provenance = [], []
    for original in read_jsonl(path):
        key = str(original["key"])
        family = "ifeval:" + str(original.get("family_id", key))
        row = request("ifeval", key, family, [{"role": "user", "content": original["prompt"]}], "en", "instruction_following")
        copy_relations(row, original, "ifeval")
        rows.append(row)
        provenance.append({"request_id": row["request_id"], "original_record": original})
    return rows, provenance, [{"source_id": "ifeval", "logical_path": "instruction_following_eval/data/input_data.jsonl", "sha256": file_hash(path)}]


def import_followbench(root):
    rows, provenance, inputs = [], [], []
    # FollowBench's English and Chinese example_id values are not parallel IDs.
    # Importing both can place translated copies of one document in different
    # partitions, so v1 deliberately keeps only the Chinese release. IFEval
    # supplies the English instruction-following coverage.
    files = [(path, language) for folder, language in (("data_zh", "zh"),)
             for path in sorted((Path(root) / folder).glob("*_constraints.json"))]
    if not files:
        raise ValueError("FollowBench root has no supported constraint files")
    for path, language in files:
        source_input = {"source_id": "followbench", "logical_path": path.relative_to(root).as_posix(),
                        "sha256": file_hash(path), "excluded_records": []}
        inputs.append(source_input)
        for original in json.loads(path.read_text(encoding="utf-8")):
            # Mixed constraints change category between levels; file and example
            # identify the initial request, whereas category is provenance only.
            family_type = path.stem.removesuffix("_constraints")
            family = f"followbench:{family_type}:{original['example_id']}"
            identity = f"{language}:{family_type}:{original['example_id']}:{original['level']}"
            if isinstance(original["instruction"], str) and not original["instruction"].strip():
                source_input["excluded_records"].append({"record_id": identity, "reason": "empty_instruction"})
                continue
            row = request("followbench", identity, family,
                          [{"role": "user", "content": original["instruction"]}], language, "instruction_following",
                          source_group_id=f"followbench:{original['source']}:{original['example_id']}")
            copy_relations(row, original, "followbench")
            rows.append(row)
            provenance.append({"request_id": row["request_id"], "original_record": original,
                               "file": path.name, "level_semantics": "constraint_evolution_not_capability_tier"})
    return rows, provenance, inputs


def assign_splits(rows):
    for group in connected_groups(rows):
        fixed = {row["split"] for row in group if row["source_id"] == "data-v3"}
        if len(fixed) > 1:
            raise ValueError("fixed legacy partitions have connected leakage")
        digest = int(group_digest(group), 16)
        if fixed:
            split = next(iter(fixed))
            if split == "calibration":
                split = ("calibration-fit", "calibration-cert")[digest % 2]
        else:
            bucket = digest % 100
            split = "train" if bucket < 60 else "validation" if bucket < 80 else "calibration-fit" if bucket < 90 else "calibration-cert"
        for row in group:
            row["split"] = split


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def prepare(data_v3, ifeval_input, followbench_root, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")
    rows, provenance, inputs = [], [], []
    for imported in (import_v3(data_v3), import_ifeval(ifeval_input), import_followbench(followbench_root)):
        rows.extend(imported[0])
        provenance.extend(imported[1])
        inputs.extend(imported[2])
    assign_splits(rows)
    audit = audit_requests(rows)
    output.mkdir(parents=True, exist_ok=True)
    for folder in ("requests", "provenance", "audit"):
        (output / folder).mkdir()
    for split in SPLITS:
        write_jsonl(output / "requests" / f"{split}.jsonl", sorted((row for row in rows if row["split"] == split), key=lambda row: row["request_id"]))
    write_jsonl(output / "provenance" / "records.jsonl", sorted(provenance, key=lambda row: row["request_id"]))
    registry = {"schema_version": "candidate-router-v1", "sources": [
        {"source_id": "data-v3", "kind": "AI_authored_synthetic", "license_id": "project_local", "license_scope": "local_synthetic_scenarios_not_customer_records", "customer_data": False},
        {"source_id": "ifeval", "kind": "public_benchmark", "source_uri": "https://github.com/google-research/google-research/tree/master/instruction_following_eval", "source_version": git_revision(ifeval_input), "source_version_evidence": "local_git_head_or_null; file_sha256_is_authoritative", "license_id": "Apache-2.0", "license_scope": "upstream_repository_notice_not_independent_legal_review", "pii_review_status": "pattern_screening_only"},
        {"source_id": "followbench", "kind": "public_benchmark", "source_uri": "https://github.com/YJiangcm/FollowBench", "source_version": git_revision(followbench_root), "source_version_evidence": "local_git_head_or_null; file_sha256_is_authoritative", "license_id": "Apache-2.0", "license_scope": "upstream_repository_notice_underlying_task_sources_not_individually_reviewed", "pii_review_status": "pattern_screening_only"},
    ]}
    write_json(output / "source-registry.json", registry)
    from .candidate_data import screen_records
    audit["provenance_screening"] = screen_records(provenance)
    write_json(output / "audit" / "summary.json", audit)
    generated = sorted(path for path in output.rglob("*") if path.is_file())
    manifest = {"schema_version": "candidate-router-v1", "inputs": inputs,
                "artifacts": {path.relative_to(output).as_posix(): file_hash(path) for path in generated},
                "partition_rule": "connected components; legacy train/validation fixed; sha256(sorted component request_ids); public 60/20/10/10; calibration 50/50",
                "excluded_inputs": [
                    "data-v3/test.jsonl",
                    "challenge",
                    "FollowBench/data/*.json (English counterpart excluded to prevent cross-language document leakage)",
                ], **audit}
    write_json(output / "manifest.json", manifest)
    return manifest


def audit_directory(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected_artifacts = {f"requests/{split}.jsonl" for split in SPLITS} | {
        "source-registry.json", "provenance/records.jsonl", "audit/summary.json"}
    if set(manifest["artifacts"]) != expected_artifacts:
        raise ValueError("manifest artifact set mismatch")
    for filename, digest in manifest["artifacts"].items():
        if file_hash(directory / filename) != digest:
            raise ValueError("artifact hash mismatch or unsafe filename")
    rows = []
    for split in SPLITS:
        partition = read_jsonl(directory / "requests" / f"{split}.jsonl")
        if any(row.get("split") != split for row in partition):
            raise ValueError("request split disagrees with filename")
        rows.extend(partition)
    result = audit_requests(rows)
    provenance = read_jsonl(directory / "provenance" / "records.jsonl")
    if Counter(row["request_id"] for row in provenance) != Counter(row["request_id"] for row in rows):
        raise ValueError("provenance must cover each request exactly once")
    registry = json.loads((directory / "source-registry.json").read_text(encoding="utf-8"))
    if {row["source_id"] for row in rows} - {source["source_id"] for source in registry["sources"]}:
        raise ValueError("unregistered source")
    if any(path.name.startswith("outcome") for path in directory.rglob("*")):
        raise ValueError("request-only pool cannot contain outcomes")
    from .candidate_data import screen_records
    result["provenance_screening"] = screen_records(provenance)
    saved_audit = json.loads((directory / "audit" / "summary.json").read_text(encoding="utf-8"))
    if saved_audit != result:
        raise ValueError("saved audit mismatch")
    for key, value in result.items():
        if manifest.get(key) != value:
            raise ValueError(f"manifest audit mismatch: {key}")
    return result
