"""Add audited training-only coverage rows to a temporary projected dataset."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from enterprise_router.candidate_data import normalized_state
from enterprise_router.train import candidate_partitions
from long_training_coverage import content_sha256, development_rows
from validate_long_direct_panel import FIXTURES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    before = candidate_partitions(args.data_dir)
    added = list(development_rows())
    partitions = [*before["train"], *before["validation"], *added]
    if len({row["id"] for row in partitions}) != len(partitions):
        raise ValueError("Augmentation contains a duplicate row id")
    for key in ("group_id", "scenario_family_id", "request_id", "conversation_id"):
        if {row[key] for row in added} & {row[key] for row in partitions[:-len(added)]}:
            raise ValueError(f"Augmentation identity overlap: {key}")
    normalized_new = {normalized_state(row["state"]) for row in added}
    if len(normalized_new) != len(added) or normalized_new & {
        normalized_state(row["state"]) for row in partitions[:-len(added)]
    }:
        raise ValueError("Augmentation contains duplicate prompts")
    exact_panel = {
        normalized_state([{"role": "user", "content": prompt}]) for fixture in FIXTURES for _, prompt in fixture
    }
    if exact_panel & normalized_new:
        raise ValueError("Augmentation overlaps the authored diagnostic")
    with (args.data_dir / "train.jsonl").open("a", encoding="utf-8") as stream:
        for row in added:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    after = candidate_partitions(args.data_dir)
    report = {
        "augmentation_sha256": content_sha256(added),
        "rows": len(added), "families": len({row["group_id"] for row in added}),
        "by_execution": Counter(row["expected_execution"] for row in added),
        "split_counts": {split: len(rows) for split, rows in after.items()},
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
