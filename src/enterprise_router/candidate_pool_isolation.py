"""Read-only quarantine of known development overlaps in a request-only pool."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .candidate_data import SPLITS, connected_groups, group_digest, normalized_state
from .candidate_dataset import audit_directory, file_hash, read_jsonl

VERSION = "candidate-pool-isolation-v1"
LEGACY_REQUESTS = (
    "public-screen-v1/requests.jsonl",
    "pilot-seed-v1/requests/train.jsonl",
    "pilot-seed-v1/requests/validation.jsonl",
    "hard-seed-v1/requests/train.jsonl",
    "hard-seed-v1/requests/validation.jsonl",
    "medium-seed-v1/requests/train.jsonl",
    "medium-seed-v1/requests/validation.jsonl",
    "bridge-seed-v1/requests/train.jsonl",
    "bridge-seed-v1/requests/validation.jsonl",
)


def state_hash(state: list[dict]) -> str:
    """Hash the full ordered conversation, independent of JSON key order."""
    encoded = json.dumps(state, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _legacy_index(legacy: dict[str, list[dict]]) -> tuple[dict, dict]:
    exact: dict[str, list[str]] = defaultdict(list)
    normalized: dict[str, list[str]] = defaultdict(list)
    for dataset, rows in legacy.items():
        for row in rows:
            identity = f"{dataset}:{row['request_id']}"
            state = row["state"]
            exact[state_hash(state)].append(identity)
            normalized[normalized_state(state)].append(identity)
    return exact, normalized


def audit_rows(pool: list[dict], legacy: dict[str, list[dict]]) -> tuple[dict, list[dict]]:
    """Expand old-request matches to whole currently known pool components."""
    exact, normalized = _legacy_index(legacy)
    decisions = []
    for group in connected_groups(pool):
        direct: dict[str, list[dict]] = {}
        for row in group:
            old_exact = set(exact.get(state_hash(row["state"]), ()))
            old_normalized = set(normalized.get(normalized_state(row["state"]), ()))
            direct[row["request_id"]] = [
                {"legacy_request": identity, "match": "exact_state" if identity in old_exact
                 else "normalized_state"}
                for identity in sorted(old_exact | old_normalized)
            ]
        triggers = sorted(identity for identity, matches in direct.items() if matches)
        decision = "excluded_known_overlap" if triggers else "no_known_overlap"
        digest = group_digest(group)
        for row in group:
            decisions.append({"request_id": row["request_id"], "source_id": row["source_id"],
                              "original_split": row["split"], "component_digest": digest,
                              "decision": decision, "direct_evidence": direct[row["request_id"]],
                              "component_triggers": triggers})
    decisions.sort(key=lambda row: row["request_id"])
    counts = Counter(row["decision"] for row in decisions)
    by_split = {split: dict(sorted(Counter(row["decision"] for row in decisions
                                         if row["original_split"] == split).items()))
                for split in SPLITS}
    summary = {"version": VERSION, "request_count": len(pool),
               "legacy_request_count": sum(map(len, legacy.values())),
               "known_component_count": len({row["component_digest"] for row in decisions}),
               "decision_counts": dict(sorted(counts.items())), "decision_counts_by_split": by_split,
               "training_ready": False, "semantic_independence": "unverified",
               "derived_relation_audit": "not_available; explicit variants and near-duplicates require review",
               "scope": "exact/normalized conversation and existing in-pool relation closure only; no outcome labels"}
    return summary, decisions


def audit_directory_inputs(root: Path) -> tuple[dict, list[dict]]:
    """Verify the frozen pool before reading it; do not inspect held-out RAG splits."""
    audit_directory(root)
    pool_paths = [root / "requests" / f"{split}.jsonl" for split in SPLITS]
    pool = [row for path in pool_paths for row in read_jsonl(path)]
    legacy_paths = [root / name for name in LEGACY_REQUESTS]
    legacy = {name.split("/")[0]: [] for name in LEGACY_REQUESTS}
    for name, path in zip(LEGACY_REQUESTS, legacy_paths):
        legacy[name.split("/")[0]].extend(read_jsonl(path))
    summary, decisions = audit_rows(pool, legacy)
    summary["input_sha256"] = {path.relative_to(root).as_posix(): file_hash(path)
                               for path in [*pool_paths, root / "provenance" / "records.jsonl",
                                            root / "manifest.json", *legacy_paths]}
    return summary, decisions


def write_bundle(root: Path, output: Path) -> dict:
    summary, decisions = audit_directory_inputs(root)
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions)
    (output / "decisions.jsonl").write_text(lines, encoding="utf-8")
    summary["decisions_sha256"] = file_hash(output / "decisions.jsonl")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False,
                                                    sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(write_bundle(arguments.pool, arguments.output), ensure_ascii=False,
                     sort_keys=True))


if __name__ == "__main__":
    main()
