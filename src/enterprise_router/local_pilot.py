"""Conservative, offline L0 review drafts; never constructs model-choice labels."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .candidate_data import audit_requests, connected_groups, group_digest
from .candidate_dataset import file_hash, read_jsonl, write_json, write_jsonl

ALLOWED_SPLITS = ("train", "validation")
ANSWERABILITY = ("self_contained", "fixture_backed", "clarification_expected",
                 "unavailable", "review_pending")
TARGETS = {"train": 240, "validation": 60}
GREEN_RULE = re.compile(r"条件和事实均已给出：绿色继续、其他停止；现在是绿色。请判断结果。[。]?$")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def review_request(row):
    """Only a literal supplied rule/fact is automatically safe for smoke inference.

    Source identifiers and legacy action suffixes do not determine answerability.
    More general public tasks require provenance and verifier review by a person.
    """
    last = row["state"][-1]
    explicit = (last["role"] == "user" and GREEN_RULE.search(last["content"]) is not None
                and not any(re.search(r"https?://|状态工具|附件稍后|实时查询", t["content"])
                            for t in row["state"]))
    return {"request_id": row["request_id"], "split": row["split"],
            "answerability": "self_contained" if explicit else "review_pending",
            "review_status": "narrow_rule_verified" if explicit else "pending",
            "review_reason": "literal_rule_and_fact_supplied" if explicit else "no_reliable_automatic_verifier",
            "required_evidence_ids": [], "required_tool_fixture_ids": [],
            "rubric_id": "literal-green-rule-v1" if explicit else None,
            "verifier_id": "manual-literal-green-rule-v1" if explicit else None,
            "critical_failures": ["contradicts_supplied_rule", "claims_external_tool_execution"] if explicit else [],
            "provenance_review_pending": True,
            "request_sha256": digest(row), "execution_ready": False}


def validate_review(review):
    if review.get("answerability") not in ANSWERABILITY:
        raise ValueError("unknown answerability state")
    if review.get("split") not in ALLOWED_SPLITS:
        raise ValueError("held-out review is forbidden")
    if review.get("execution_ready") is not False:
        raise ValueError("L0 drafts cannot enable execution")
    if review["answerability"] == "fixture_backed" and not (
            review.get("required_evidence_ids") or review.get("required_tool_fixture_ids")):
        raise ValueError("fixture_backed requires fixture references")


def select_groups(rows, targets=None):
    """Include complete groups in stable order, even when the target is exceeded."""
    targets = TARGETS if targets is None else targets
    if set(targets) != set(ALLOWED_SPLITS) or any(type(n) is not int or n < 0 for n in targets.values()):
        raise ValueError("targets must be nonnegative train/validation counts")
    audit_requests(rows)
    if any(row["split"] not in ALLOWED_SPLITS for row in rows):
        raise ValueError("held-out rows forbidden")
    selected, counts = [], Counter()
    for group in sorted(connected_groups(rows), key=group_digest):
        split = group[0]["split"]
        if counts[split] < targets[split]:
            selected.extend(sorted(group, key=lambda r: r["request_id"]))
            counts[split] += len(group)
    return selected, {s: counts[s] - targets[s] for s in ALLOWED_SPLITS}


def prepare_local_pilot(input_directory, output_directory, targets=None, smoke_count=5):
    root, output = Path(input_directory), Path(output_directory)
    if type(smoke_count) is not int or smoke_count < 0:
        raise ValueError("smoke_count must be nonnegative")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output must be empty; review artifacts are immutable")
    rows, inputs = [], []
    # No glob, mixed provenance scan, held-out hash or calibration file reads.
    for split in ALLOWED_SPLITS:
        path = root / "requests" / f"{split}.jsonl"
        partition = read_jsonl(path)
        if any(row["split"] != split for row in partition):
            raise ValueError("partition disagrees with filename")
        rows.extend(partition)
        inputs.append({"path": f"requests/{split}.jsonl", "sha256": file_hash(path)})
    audit = audit_requests(rows)
    reviews = [review_request(row) for row in sorted(rows, key=lambda r: r["request_id"])]
    for review in reviews:
        validate_review(review)
    selected, deviations = select_groups(rows, targets)
    by_id = {r["request_id"]: r for r in reviews}
    # Train-only operational smoke is separate from the complete-group pilot draft.
    # One request per connected group avoids five variants of the same family.
    smoke = []
    for group in sorted(connected_groups(rows), key=group_digest):
        eligible = [r for r in sorted(group, key=lambda r: r["request_id"])
                    if r["split"] == "train" and by_id[r["request_id"]]["answerability"] == "self_contained"]
        if eligible and len(smoke) < smoke_count:
            smoke.append(eligible[0])
    summary = {"schema_version": "local-pilot-review-v1", "input_files": inputs,
               "request_count": len(rows), "connected_group_count": audit["connected_group_count"],
               "answerability_counts": dict(sorted(Counter(r["answerability"] for r in reviews).items())),
               "target_counts": TARGETS if targets is None else targets,
               "draft_counts": dict(sorted(Counter(r["split"] for r in selected).items())),
               "target_deviations": deviations, "draft_sha256": digest(selected),
               "reviews_sha256": digest(reviews), "smoke_sha256": digest(smoke),
               "smoke_count": len(smoke), "smoke_target": smoke_count,
               "smoke_complete": len(smoke) == smoke_count,
               "smoke_scope": "train_only_operational_smoke_not_formal_outcomes_or_pilot_sampling",
               "provenance_review_pending": True,
               "provenance_policy": "mixed_partition_sidecar_not_read",
               "remaining_gates": ["split_specific_provenance_review", "fixture_and_rubric_review",
                                   "lane_counts_review", "model_revision_and_budget_freeze"],
               "outcome_count": 0, "training_ready": False, "execution_ready": False}
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "review-sidecar.jsonl", reviews)
    write_jsonl(output / "requests-draft.jsonl", selected)
    write_jsonl(output / "smoke-train.jsonl", smoke)
    write_json(output / "summary.json", summary)
    return summary
