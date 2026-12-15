"""Required evidence artifacts for thesis optimization experiments."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

CONCLUSION_FIELDS = ("summary", "evidence_scope", "decision", "limitations")
RESERVED_FILENAMES = {"test.jsonl", "newtest.jsonl", "challenge.jsonl", "shadow-test.jsonl", "external-test.jsonl"}
RESERVED_PREFIXES = (
    "reports/evidence/r162/",
    "reports/evidence/dialogue-shortcuts",
    "reports/evidence/dialogue-sensitivity",
    "reports/evidence/matched-inputs",
    "data-public-diagnostics",
)
EXPERIMENT_ID = re.compile(r"[A-Z][A-Z0-9_-]*\Z")
ROOT = Path(__file__).resolve().parents[2]


def _normalized_path(path, dir_fd=None):
    candidate = Path(path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        if dir_fd is None:
            base = Path.cwd()
        else:
            try:
                base = Path(f"/dev/fd/{dir_fd}").resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise PermissionError(f"Unverifiable research input dir_fd: {dir_fd}") from exc
            if not base.is_dir():
                raise PermissionError(f"Unverifiable research input dir_fd: {dir_fd}")
        resolved = (base / candidate).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def reserved_input(path):
    normalized = _normalized_path(path)
    name = Path(normalized).name
    parts = Path(normalized).parts
    if name in RESERVED_FILENAMES or normalized.endswith("scripts/free_dialogue_cases.py"):
        return True
    if any(part.startswith("data-public-diagnostics") for part in parts):
        return True
    return any(normalized.startswith(prefix) or f"/{prefix}" in normalized for prefix in RESERVED_PREFIXES)


def install_reserved_input_guard():
    blocked = []

    def audit(event, arguments):
        if event in ("open", "os.open"):
            candidate = os.fsdecode(arguments[0])
            if event == "open" and len(arguments) > 1 and arguments[1] is None and not Path(candidate).is_absolute():
                blocked.append(candidate)
                raise PermissionError(f"Reserved research input: unverifiable relative os.open; use an absolute path: {candidate}")
            dir_fd = arguments[3] if event == "os.open" and len(arguments) > 3 else None
            try:
                normalized = _normalized_path(candidate, dir_fd=dir_fd)
            except PermissionError:
                blocked.append(candidate)
                raise
            if reserved_input(normalized):
                blocked.append(candidate)
                raise PermissionError(f"Reserved research input: {candidate}")

    sys.addaudithook(audit)
    return blocked


def replay_output(path):
    path = Path(path)
    return path.with_name(f"{path.name}-REPLAY")


def checkpoint_replay_root(checkpoint_root, experiment_output):
    return replay_output(Path(checkpoint_root) / Path(experiment_output).name.lower())


def refresh_manifest(target):
    target = Path(target)
    required = ("protocol.json", "result.json", "conclusion.md", "reproduce.sh")
    for name in required:
        if not (target / name).is_file():
            raise ValueError(f"Missing required experiment artifact: {name}")
    artifacts = sorted(path for path in target.rglob("*")
                       if path.is_file() and path.name != "manifest.json")
    manifest = {
        "experiment_id": target.name,
        "coverage": "recursive_all_files",
        "sha256": {path.relative_to(target).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in artifacts},
    }
    (target / "manifest.json").write_text(_json_text(manifest), encoding="utf-8")
    return manifest


def _validated_conclusion(conclusion):
    if not isinstance(conclusion, dict):
        raise ValueError("Experiment conclusion must be an object")
    for field in CONCLUSION_FIELDS:
        if not isinstance(conclusion.get(field), str) or not conclusion[field].strip():
            raise ValueError(f"Experiment conclusion requires nonempty {field}")
    return {field: conclusion[field].strip() for field in CONCLUSION_FIELDS}


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def write_experiment(root, experiment_id, protocol, result, conclusion, reproduce_command):
    conclusion = _validated_conclusion(conclusion)
    if not isinstance(experiment_id, str) or not EXPERIMENT_ID.fullmatch(experiment_id):
        raise ValueError("Experiment ID must be a safe uppercase identifier")
    if not isinstance(reproduce_command, str) or not reproduce_command.strip() or "\x00" in reproduce_command:
        raise ValueError("A nonempty reproduce command is required")
    if not isinstance(protocol, dict) or not isinstance(result, dict):
        raise ValueError("Protocol and result must be objects")

    artifacts = {
        "protocol.json": _json_text(protocol),
        "result.json": _json_text(result),
        "conclusion.md": (
            f"# {experiment_id} 研究结论\n\n"
            f"## 观察结果\n\n{conclusion['summary']}\n\n"
            f"## 证据范围\n\n{conclusion['evidence_scope']}\n\n"
            f"## 研究决定\n\n{conclusion['decision']}\n\n"
            f"## 限制\n\n{conclusion['limitations']}\n"
        ),
        "reproduce.sh": f"#!/usr/bin/env bash\nset -euo pipefail\n{reproduce_command.strip()}\n",
    }
    root = Path(root)
    target = root / experiment_id
    root.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    for name, content in artifacts.items():
        path = target / name
        path.write_text(content, encoding="utf-8")
        if name == "reproduce.sh":
            path.chmod(0o755)
    manifest = {
        "experiment_id": experiment_id,
        "sha256": {name: hashlib.sha256((target / name).read_bytes()).hexdigest() for name in sorted(artifacts)},
    }
    (target / "manifest.json").write_text(_json_text(manifest), encoding="utf-8")
