"""Audit thesis experiment artifacts and the integrity of their conclusions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REQUIRED = ("protocol.json", "result.json", "conclusion.md", "reproduce.sh", "manifest.json")
SECTIONS = ("观察结果", "证据范围", "研究决定", "限制")


def _find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            yield value[key]
        for child in value.values():
            yield from _find_key(child, key)
    elif isinstance(value, list):
        for child in value:
            yield from _find_key(child, key)


def audit_experiment_tree(root):
    root = Path(root)
    experiments = {}
    for target in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")):
        for name in REQUIRED:
            if not (target / name).is_file():
                raise ValueError(f"{target.name}: missing {name}; conclusion.md is mandatory")
        conclusion = (target / "conclusion.md").read_text(encoding="utf-8")
        for section in SECTIONS:
            marker = f"## {section}"
            if marker not in conclusion:
                raise ValueError(f"{target.name}: conclusion missing section {section}")
            start = conclusion.index(marker) + len(marker)
            end = conclusion.find("\n## ", start)
            if not conclusion[start:end if end >= 0 else len(conclusion)].strip():
                raise ValueError(f"{target.name}: conclusion section {section} is empty")
        manifest = json.loads((target / "manifest.json").read_text())
        required_hashes = set(REQUIRED) - {"manifest.json"}
        if not required_hashes.issubset(manifest["sha256"]):
            raise ValueError(f"{target.name}: manifest sha256 must cover {sorted(required_hashes)}")
        for name, expected in manifest["sha256"].items():
            if not (target / name).is_file():
                raise ValueError(f"{target.name}: missing manifest artifact {name}")
            actual = hashlib.sha256((target / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"{target.name}: hash mismatch for {name}")
        protocol = json.loads((target / "protocol.json").read_text())
        result = json.loads((target / "result.json").read_text())
        if any(_find_key(protocol, "test_used")) or any(_find_key(result, "test_used")):
            raise ValueError(f"{target.name}: test access is forbidden during optimization")
        status = result.get("status")
        if status not in ("completed", "failed", "blocked"):
            raise ValueError(f"{target.name}: unknown experiment status")
        if status in ("failed", "blocked") and result.get("research_passed") is True:
            raise ValueError(f"{target.name}: failed experiment cannot be a research pass")
        pending = sum(value for value in _find_key(result, "pending_human") if isinstance(value, int))
        if pending and any(_find_key(result, "human_review_completed")):
            raise ValueError(f"{target.name}: pending_human cannot be claimed as completed human review")
        experiments[target.name] = {"status": status, "integrity": "passed"}
    return {"status": "completed", "experiments": experiments, "experiment_count": len(experiments)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Expected a new audit path")
    result = audit_experiment_tree(args.root)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "experiment_count": result["experiment_count"]}))


if __name__ == "__main__":
    main()
