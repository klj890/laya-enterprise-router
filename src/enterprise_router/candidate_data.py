"""Standard-library contracts and leakage checks for unlabelled request pools."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter

SPLITS = ("train", "validation", "calibration-fit", "calibration-cert")
RELATIONS = ("family_id", "conversation_id", "document_id", "repo_id", "source_group_id")
REQUEST_FIELDS = {"request_id", "source_id", "split", "language", "task_type", "state", *RELATIONS}
SCREENING_PATTERNS = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "credential_token": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
}


def screen_records(rows):
    findings = []
    for row in rows:
        serialized = json.dumps(row, ensure_ascii=False)
        for category, pattern in SCREENING_PATTERNS.items():
            if pattern.search(serialized):
                findings.append({"request_id": row["request_id"], "category": category})
    findings.sort(key=lambda finding: (finding["request_id"], finding["category"]))
    return {"scope": "pattern_screening_only_not_privacy_or_secret_absence_guarantee",
            "public_person_names": "not_classified_as_customer_pii", "finding_count": len(findings),
            "review_required": bool(findings), "findings": findings}


def normalized_state(state):
    """Compare complete conversations after Unicode/case/whitespace normalization."""
    return json.dumps([
        [turn["role"], re.sub(r"\s+", "", unicodedata.normalize("NFKC", turn["content"])).casefold()]
        for turn in state
    ], ensure_ascii=False, separators=(",", ":"))


def validate_request(row):
    if not isinstance(row, dict) or set(row) != REQUEST_FIELDS:
        raise ValueError("request fields differ from request-only schema")
    for key in ("request_id", "source_id", "family_id", "source_group_id", "language", "task_type"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise ValueError(f"invalid {key}")
    for key in ("conversation_id", "document_id", "repo_id"):
        if row[key] is not None and (not isinstance(row[key], str) or not row[key].strip()):
            raise ValueError(f"invalid {key}")
    if row["split"] not in SPLITS:
        raise ValueError("invalid split")
    if not isinstance(row["state"], list) or not row["state"]:
        raise ValueError("state must be a nonempty conversation")
    for turn in row["state"]:
        if not isinstance(turn, dict) or set(turn) != {"role", "content"}:
            raise ValueError("invalid conversation turn")
        if turn["role"] not in ("system", "user", "assistant", "tool"):
            raise ValueError("invalid role")
        if not isinstance(turn["content"], str) or not turn["content"].strip():
            raise ValueError("invalid turn content")
    if not any(turn["role"] == "user" for turn in row["state"]):
        raise ValueError("conversation requires a user turn")


def connected_groups(rows):
    """Transitive relationships include normalized duplicates across all sources."""
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, row in enumerate(rows):
        keys = [(field, row[field]) for field in RELATIONS if row[field] is not None]
        keys.append(("normalized_state", normalized_state(row["state"])))
        for key in keys:
            if key in seen:
                parents[find(index)] = find(seen[key])
            else:
                seen[key] = index
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(find(index), []).append(row)
    return list(groups.values())


def group_digest(group):
    identities = sorted(row["request_id"] for row in group)
    return hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()


def audit_requests(rows):
    for row in rows:
        validate_request(row)
    ids = [row["request_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate request_id")
    groups = connected_groups(rows)
    leaked = [sorted(row["request_id"] for row in group)
              for group in groups if len({row["split"] for row in group}) > 1]
    if leaked:
        raise ValueError(f"cross-split connected groups: {leaked[:3]}")
    return {"status": "passed", "request_count": len(rows), "connected_group_count": len(groups),
            "split_counts": {split: sum(row["split"] == split for row in rows) for split in SPLITS},
            "source_counts": dict(sorted(Counter(row["source_id"] for row in rows).items())),
            "screening": screen_records(rows),
            "shadow_test": "not_constructed", "outcome_count": 0, "training_ready": False}
