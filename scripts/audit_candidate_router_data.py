"""Validate a prepared request pool and its artifact hashes offline."""
import argparse
import json
from pathlib import Path

from enterprise_router.candidate_data import audit_requests
from enterprise_router.candidate_dataset import audit_directory, file_hash, read_jsonl


DEVELOPMENT_REQUESTS = {"train": 240, "validation": 60}
DEVELOPMENT_SIDECARS = ("fixtures.jsonl", "answerability.jsonl", "rubrics.jsonl", "verifiers.jsonl")


def audit_development_panel(directory, expected_manifest_sha256):
    """Audit only the frozen synthetic development transfer bundle."""
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    if manifest_path.is_symlink() or file_hash(manifest_path) != expected_manifest_sha256:
        raise ValueError("Development panel manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = (*(f"requests/{split}.jsonl" for split in DEVELOPMENT_REQUESTS), *DEVELOPMENT_SIDECARS)
    if (set(manifest["file_sha256"]) != set(names)
            or manifest["split_counts"] != {**DEVELOPMENT_REQUESTS, "calibration-fit": 0, "calibration-cert": 0}
            or manifest["execution_ready"] is not False or manifest["training_ready"] is not False
            or manifest["matrix"]["expected_slots"] != 1200 or manifest["matrix"]["recorded_slots"] != 0):
        raise ValueError("Manifest is not the request-only synthetic development panel")
    for name in names:
        path = directory / name
        if path.resolve() != path or file_hash(path) != manifest["file_sha256"][name]:
            raise ValueError(f"Development panel file SHA-256 mismatch: {name}")
    rows = []
    for split, expected_count in DEVELOPMENT_REQUESTS.items():
        requests = read_jsonl(directory / f"requests/{split}.jsonl")
        if len(requests) != expected_count or any(row["split"] != split for row in requests):
            raise ValueError(f"Invalid development request split: {split}")
        rows.extend(requests)
    summary = audit_requests(rows)
    if summary["screening"]["finding_count"] or any(row["source_id"] != "candidate-target-development-v1" for row in rows):
        raise ValueError("Unexpected source or content screening findings in synthetic panel")
    ids = [row["request_id"] for row in rows]
    for name in DEVELOPMENT_SIDECARS:
        if [row["request_id"] for row in read_jsonl(directory / name)] != ids:
            raise ValueError(f"Development sidecar does not match the request ordering: {name}")
    return {**summary, "manifest_sha256": expected_manifest_sha256, "verified_files": list(names),
            "expected_outcome_slots": 1200, "recorded_outcome_slots": 0, "execution_ready": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--data-dir")
    mode.add_argument("--development-panel")
    parser.add_argument("--expected-manifest-sha256")
    args = parser.parse_args()
    if bool(args.development_panel) != bool(args.expected_manifest_sha256):
        parser.error("--development-panel and --expected-manifest-sha256 must be supplied together")
    summary = (audit_development_panel(args.development_panel, args.expected_manifest_sha256)
               if args.development_panel else audit_directory(args.data_dir or "data/candidate-router-v1"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
