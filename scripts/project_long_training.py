"""Audit or stage short and projected long train/validation inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from enterprise_router.long_task import plan_request
from enterprise_router.runtime import LABELS, read_rows
from enterprise_router.train import candidate_partitions


def project(row, split, tokenizer, *, include_components=False):
    state = row["state"]
    if not state or state[-1]["role"] != "user" or row["split"] != split:
        raise ValueError(f"Invalid long input {row['id']}")
    plan = plan_request(state[-1]["content"], tokenizer)
    if plan["status"] != "ready_structural_only":
        raise ValueError(f"Cannot project {row['id']}: {plan.get('reason')}")
    for expected, task in zip(row["subtasks"], plan["tasks"], strict=True):
        if any(task[key] != expected[key] for key in ("subtask_id", "text", "source_span", "dependencies")):
            raise ValueError(f"Task alignment drift: {row['id']}")
        for constraint in expected["shared_constraints"]:
            if constraint.startswith("租户=") and constraint.split("=", 1)[1] not in task["shared_context"]:
                raise ValueError(f"Required tenant context was lost: {row['id']}")
        if expected["gold_action"] not in LABELS:
            raise ValueError(f"Unknown action: {row['id']}")
        projection = {
            "id": f"{row['id']}:{task['subtask_id']}",
            "group_id": row["group_id"], "request_id": row["request_id"],
            "scenario_family_id": row["scenario_family_id"], "conversation_id": row["conversation_id"],
            "split": split, "domain": row["domain"], "label": expected["gold_action"],
            "expected_execution": expected["expected_execution"],
            "state": [*state[:-1], {"role": "user", "content": "\n".join(
                part for part in (task["shared_context"], task["text"]) if part
            )}],
            "projected_subtask_id": task["subtask_id"],
        }
        if include_components:
            projection["projection_components"] = {"task": task["text"], "shared": task["shared_context"]}
        yield projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-data", type=Path, default=Path("data-v3"))
    parser.add_argument("--long-data", type=Path, default=Path("data-v3-long"))
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/run-3/tokenizer"))
    parser.add_argument("--scratch", type=Path, help="Write rows to a new temporary directory")
    parser.add_argument("--output", required=True, type=Path, help="Small audit report")
    args = parser.parse_args()
    if args.output.exists() or args.scratch is not None and args.scratch.exists():
        parser.error("Expected unused output and scratch paths")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    short = candidate_partitions(args.short_data)
    inputs = {}
    partitions = {}
    counts = {}
    for split in ("train", "validation"):
        plain_path = args.short_data / f"{split}.jsonl"
        long_path = args.long_data / f"{split}.jsonl"
        raw = long_path.read_bytes()
        long_requests = [json.loads(line) for line in raw.splitlines()]
        projected = [item for row in long_requests for item in project(row, split, tokenizer)]
        partitions[split] = [*short[split], *projected]
        inputs[str(plain_path)] = hashlib.sha256(plain_path.read_bytes()).hexdigest()
        inputs[str(long_path)] = hashlib.sha256(raw).hexdigest()
        counts[split] = {"short_requests": len(short[split]), "long_requests": len(long_requests),
                         "projected_rows": len(projected), "all_requests": len({
                             row["request_id"] for row in partitions[split]
                         }), "projected_actions": Counter(row["label"] for row in projected)}
        if counts[split]["all_requests"] != len(short[split]) + len(long_requests):
            raise ValueError(f"Duplicate short or long request identifier: {split}")
    for key in ("id", "group_id", "request_id", "scenario_family_id", "conversation_id"):
        if {row[key] for row in partitions["train"]} & {row[key] for row in partitions["validation"]}:
            raise ValueError(f"Cross-split overlap: {key}")
    from_train = {normalized_state(row["state"]) for row in partitions["train"]}
    overlaps = [row["id"] for row in partitions["validation"] if normalized_state(row["state"]) in from_train]
    if args.scratch is not None and not overlaps:
        args.scratch.mkdir()
        for split, rows in partitions.items():
            with (args.scratch / f"{split}.jsonl").open("x", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            read_rows(args.scratch / f"{split}.jsonl", split)
    result = {
        "scope": "frozen train and validation only; projected conversations preserve source IDs",
        "inputs_sha256": inputs, "counts": counts, "exact_normalized_cross_split_overlap": overlaps,
        "structural_projection_audit_passed": not overlaps, "staged_rows": args.scratch is not None and not overlaps,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
