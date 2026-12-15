"""Build the frozen v4 counterfactual development partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.dataset_v4 import SPLIT_FAMILIES, audit_rows, build_partitions


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new output directory")
    partitions = build_partitions()
    audit_rows(partitions)
    output.mkdir(parents=True)
    for split, rows in partitions.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    review_rows = []
    for split, rows in partitions.items():
        families = sorted({row["scenario_family_id"] for row in rows})
        for family in families:
            review_rows.append({
                "scenario_family_id": family,
                "split": split,
                "review_status": "pending_human",
                "reviewer": None,
                "reviewed_at": None,
                "notes": "Independent human semantic review has not been performed.",
            })
    with (output / "annotation-review.jsonl").open("w", encoding="utf-8") as stream:
        for row in review_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(output / "disputes.json", [])
    manifest = {
        "dataset": "data-v4-counterfactual-structural-v3",
        "synthetic": True,
        "scope": "development only; no test partition and no customer records",
        "families": {split: len({row["scenario_family_id"] for row in rows}) for split, rows in partitions.items()},
        "counts": {split: len(rows) for split, rows in partitions.items()},
        "expected_families": SPLIT_FAMILIES,
        "sha256": {split: sha256(output / f"{split}.jsonl") for split in partitions},
        "annotation_review": {"status": "pending_human", "families": len(review_rows)},
        "test_created": False,
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "counts": manifest["counts"], "test_created": False}))


if __name__ == "__main__":
    main()
