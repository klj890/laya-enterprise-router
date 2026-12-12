"""Stage long-only train and validation data in the experiment scratch directory."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from context_pair_training import training_rows
from enterprise_router.candidate_data import normalized_state
from enterprise_router.train import candidate_partitions
from long_training_coverage import development_rows
from project_long_training import project
from validate_context_pair_training import FRESH_CASES
from validate_contextual_readout import paired_rows
from validate_lexical_routing import pair
from validate_long_direct_panel import panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scratch.exists() or args.output.exists():
        parser.error("Scratch and evidence paths must be new")
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    data = Path("data-v3-long")
    manifest = json.loads((data / "manifest.json").read_text())
    partitions = {}
    for split in ("train", "validation"):
        rows, sha256 = pair(data / f"{split}.jsonl")
        if manifest["sha256"][split] != sha256 or manifest["counts"][split] != len(rows):
            raise ValueError(f"Frozen {split} input differs from the manifest")
        partitions[split] = [item for row in rows for item in project(row, split, tokenizer)]

    paired = training_rows(tokenizer, explicit=False)
    coverage = list(development_rows())
    diagnostics = [*paired_rows(tokenizer), *paired_rows(tokenizer, cases=FRESH_CASES)]
    for row in panel(tokenizer):
        identity = row["id"]
        metadata = {"request_id": identity, "group_id": identity, "conversation_id": identity,
                    "domain": "supplemental", "split": "validation"}
        diagnostics.extend(project({**row, **metadata}, "validation", tokenizer))
    projected = [*partitions["train"], *paired, *coverage]
    forbidden = {normalized_state(row["state"]) for row in [*partitions["validation"], *diagnostics]}
    if any(normalized_state(row["state"]) in forbidden for row in projected):
        raise ValueError("A long training row overlaps a development input")
    additions = [*paired, *coverage]
    for key in ("id", "scenario_family_id", "request_id", "conversation_id"):
        if {row[key] for row in additions} & {row[key] for row in partitions["train"]}:
            raise ValueError(f"New training {key} overlaps frozen long training")

    args.scratch.mkdir()
    for split, rows in (("train", projected), ("validation", partitions["validation"])):
        with (args.scratch / f"{split}.jsonl").open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    staged = candidate_partitions(args.scratch)
    report = {"reading_scope": ["long/train", "long/validation", "authored development diagnostics"],
              "frozen_source_requests": {split: manifest["counts"][split] for split in staged},
              "frozen_source_sha256": {split: manifest["sha256"][split] for split in staged},
              "added_context_pair_requests": len({row["request_id"] for row in paired}),
              "added_coverage_requests": len(coverage), "splits": {}}
    for split, rows in staged.items():
        report["splits"][split] = {"requests": len({row["request_id"] for row in rows}), "rows": len(rows),
                                   "actions": Counter(row["label"] for row in rows),
                                   "sha256": hashlib.sha256((args.scratch / f"{split}.jsonl").read_bytes()).hexdigest()}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")


if __name__ == "__main__":
    main()
