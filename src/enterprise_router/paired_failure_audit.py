"""Replayable review bundle for the 39 joint failures in the public screen.

This is development triage, not a relabeling of frozen scores or a source of
independent training/test rows. Semantic diagnoses remain pending human review.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path

from . import paired_screen_next as nine
from . import public_screen_v4b_batch_quality as four
from .public_benchmark_protocol import canonical, read_rows, sha, strict_load
from .public_screen_runner import atomic_json, digest


VERSION = "paired-failure-audit-v1"
EXPECTED_FAILURE_PAIRS = {
    "truncation/truncation": 18,
    "strict_mismatch/strict_mismatch": 20,
    "truncation/strict_mismatch": 1,
}


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_bundle(dataset: Path, four_evidence: Path, nine_evidence: Path,
                 v5b_evidence: Path) -> tuple[dict, list[dict]]:
    """Re-score both immutable runs before exposing joint-failure review rows."""
    dataset, four_evidence, nine_evidence, v5b_evidence = map(
        Path, (dataset, four_evidence, nine_evidence, v5b_evidence))
    four_run, four_rows = four.load_evidence(
        four_evidence, dataset,
        four.ROOT / "reports/evidence/public-screen-v4-batch8-4b-feasibility-v1")
    nine_run, nine_rows = nine.load_evidence(
        nine_evidence, dataset, four_evidence, v5b_evidence)
    requests = read_rows(dataset / "requests.jsonl")
    verifiers = read_rows(dataset / "verifiers.jsonl")
    plan = strict_load((nine_evidence / "plan.json").read_text())
    if (len(requests) != 120 or len(verifiers) != 120
            or len(four_rows) != 120 or len(nine_rows) != 120
            or len(plan["requests"]) != 120):
        raise ValueError("public screen cardinality drift")
    by_four = {row["sequence_index"]: row for row in four_rows}
    by_nine = {row["sequence_index"]: row for row in nine_rows}
    if set(by_four) != set(range(120)) or set(by_nine) != set(range(120)):
        raise ValueError("public screen sequence drift")

    review_rows = []
    pair_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for index, (request, verifier, cap) in enumerate(
            zip(requests, verifiers, plan["requests"])):
        left, right = by_four[index], by_nine[index]
        if (left["request_id"] != request["request_id"]
                or right["request_id"] != request["request_id"]
                or verifier["request_id"] != request["request_id"]
                or cap["request_id"] != request["request_id"]
                or left["request_sha256"] != digest(request)
                or right["request_sha256"] != digest(request)):
            raise ValueError("paired request binding drift")
        if left["pass"] or right["pass"]:
            continue
        pair = f"{left['failure_type']}/{right['failure_type']}"
        pair_counts[pair] += 1
        source_counts[request["source_id"]] += 1
        review_rows.append({
            "version": VERSION,
            "data_scope": "public_screening_dev_not_independent",
            "sequence_index": index,
            "request_id": request["request_id"],
            "family_id": request["family_id"],
            "source_id": request["source_id"],
            "request_sha256": digest(request),
            "request_state": request["state"],
            "verifier": verifier,
            "verifier_sha256": digest(verifier),
            "max_new_tokens": cap["max_new_tokens"],
            "failure_pair": pair,
            "four": {
                "outcome_sha256": digest(left),
                "response": left["response"],
                "response_sha256": _text_sha256(left["response"]),
                "finish_reason": left["finish_reason"],
                "failure_type": left["failure_type"],
                "usage": left["usage"],
            },
            "nine": {
                "outcome_sha256": digest(right),
                "response": right["response"],
                "response_sha256": _text_sha256(right["response"]),
                "finish_reason": right["finish_reason"],
                "failure_type": right["failure_type"],
                "usage": right["usage"],
            },
            "review_status": "pending_human",
            "review_category": None,
            "review_note": None,
        })
    if len(review_rows) != 39 or dict(pair_counts) != EXPECTED_FAILURE_PAIRS:
        raise ValueError("joint failure distribution drift")
    summary = {
        "version": VERSION,
        "data_scope": "public_screening_dev_not_independent",
        "status": "machine_triage_complete_human_review_pending",
        "reviewed_count": 0,
        "pending_count": len(review_rows),
        "joint_failure_count": len(review_rows),
        "failure_pairs": dict(sorted(pair_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "four_pass_count": four_run["pass_count"],
        "nine_pass_count": nine_run["pass_count"],
        "oracle_pass_count": 120 - len(review_rows),
        "quality_gate_required": 96,
        "quality_gate_passed": False,
        "input_sha256": {
            "requests.jsonl": sha(dataset / "requests.jsonl"),
            "verifiers.jsonl": sha(dataset / "verifiers.jsonl"),
            "4b/plan.json": sha(four_evidence / "plan.json"),
            "4b/run.json": sha(four_evidence / "run.json"),
            "4b/outcomes.jsonl": sha(four_evidence / "outcomes.jsonl"),
            "9b/plan.json": sha(nine_evidence / "plan.json"),
            "9b/run.json": sha(nine_evidence / "run.json"),
            "9b/outcomes.jsonl": sha(nine_evidence / "outcomes.jsonl"),
        },
        "review_protocol": (
            "Original scores are immutable. A human reviewer must inspect the "
            "question, reference contract, and full model responses; this bundle "
            "does not assert semantic causes or authorize training."
        ),
    }
    return summary, review_rows


def write_bundle(output: Path, summary: dict, rows: list[dict]) -> None:
    """Create a new immutable-by-convention artifact directory, never overwrite."""
    output = Path(output)
    if output.exists():
        raise ValueError("audit output already exists")
    output.mkdir(parents=True)
    rows_file = output / "review.jsonl"
    rows_file.write_text("".join(canonical(row) + "\n" for row in rows))
    atomic_json(output / "summary.json", {**summary,
                "review_jsonl_sha256": sha(rows_file)})


def load_bundle(output: Path, dataset: Path, four_evidence: Path,
                nine_evidence: Path, v5b_evidence: Path) -> tuple[dict, list[dict]]:
    """Reject drift and any unreviewed-to-reviewed status mutation."""
    output = Path(output)
    if (output.is_symlink() or {path.name for path in output.iterdir()} !=
            {"summary.json", "review.jsonl"}
            or any(path.is_symlink() for path in output.iterdir())):
        raise ValueError("audit artifact drift")
    actual_summary = strict_load((output / "summary.json").read_text())
    actual_rows = read_rows(output / "review.jsonl")
    summary, rows = build_bundle(dataset, four_evidence, nine_evidence, v5b_evidence)
    expected_summary = {**summary, "review_jsonl_sha256": sha(output / "review.jsonl")}
    if actual_summary != expected_summary or actual_rows != rows:
        raise ValueError("audit content drift")
    return actual_summary, actual_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--four-evidence", type=Path, required=True)
    parser.add_argument("--nine-evidence", type=Path, required=True)
    parser.add_argument("--v5b-evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary, rows = build_bundle(args.dataset, args.four_evidence,
                                 args.nine_evidence, args.v5b_evidence)
    write_bundle(args.output, summary, rows)
    print(canonical({"status": summary["status"],
                     "pending_count": summary["pending_count"],
                     "oracle_pass_count": summary["oracle_pass_count"]}))
