"""Bind separately supplied reviewer annotations to the immutable development failures."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from enterprise_router.paired_failure_audit import load_bundle
from enterprise_router.public_benchmark_protocol import read_rows, sha
from enterprise_router.public_screen_runner import digest


REFERENCE_STATUSES = {"confirmed", "disputed", "uncertain"}
OUTCOME_CAUSES = {"truncated", "truncated_after_answer", "wrong_answer", "format_only", "checker_boundary", "uncertain"}


def template(rows):
    return [{"request_id": row["request_id"], "evidence_row_sha256": digest(row), "reviewer": None,
             "reference_status": None, "four_cause": None, "nine_cause": None, "notes": None} for row in rows]


def inspect(source, submissions):
    expected = {row["request_id"]: row for row in template(source)}
    returned = set()
    references, causes = Counter(), Counter()
    for row in submissions:
        request = row["request_id"]
        original = expected.get(request)
        if original is None or request in returned or row.keys() != original.keys():
            raise ValueError(f"Unexpected, duplicate, or malformed submission: {request}")
        if row["evidence_row_sha256"] != original["evidence_row_sha256"]:
            raise ValueError(f"Review points to different evidence: {request}")
        if row == original:
            # A template row without an annotation still counts as pending.
            returned.add(request)
            continue
        if (not isinstance(row["reviewer"], str) or not row["reviewer"].strip()
                or not isinstance(row["notes"], str) or not row["notes"].strip()
                or row["reference_status"] not in REFERENCE_STATUSES
                or row["four_cause"] not in OUTCOME_CAUSES or row["nine_cause"] not in OUTCOME_CAUSES):
            raise ValueError(f"Unfinished reviewer annotation: {request}")
        returned.add(request)
        references[row["reference_status"]] += 1
        causes.update((row["four_cause"], row["nine_cause"]))
    reviewed = sum(references.values())
    return {"requests": len(expected), "annotations_received": reviewed, "pending": len(expected) - reviewed,
            "reference_status_counts": dict(references), "cause_counts": dict(causes),
            "all_annotations_present": len(expected) == reviewed,
            "reviewer_identity_authenticated": False, "execution_authorized": False, "training_ready": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true", help="Write a hash-bound JSONL template to stdout")
    mode.add_argument("--submissions", type=Path, help="Inspect returned JSONL and print an aggregate to stdout")
    args = parser.parse_args()
    evidence = Path("reports/evidence")
    summary, source = load_bundle(evidence / "paired-failure-audit-v1",
                                  Path("data/candidate-router-v1/public-screen-v1"),
                                  evidence / "public-screen-v4b-batch8-4b-quality-v1",
                                  evidence / "paired-screen-next-v1/run",
                                  evidence / "public-screen-v5b-batch8-9b-feasibility-v1")
    if args.template:
        for row in template(source):
            print(json.dumps(row, ensure_ascii=False))
        return
    reviews = read_rows(args.submissions)
    result = {**inspect(source, reviews), "source_review_sha256": summary["review_jsonl_sha256"],
              "submissions_sha256": sha(args.submissions)}
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
