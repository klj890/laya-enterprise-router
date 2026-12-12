"""Count context-dependent labels for repeated task text in long development data."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from transformers import AutoTokenizer

from enterprise_router.candidate_data import normalized_state
from project_long_training import project
from validate_contextual_readout import paired_rows
from validate_lexical_routing import pair


def inspect(rows):
    groups = defaultdict(lambda: defaultdict(set))
    for row in rows:
        state = row["state"]
        task = row["projection_components"]["task"]
        task_only = [*state[:-1], {"role": "user", "content": task}]
        groups[normalized_state(task_only)][normalized_state(state)].add(row["label"])
    repeats = [variants for variants in groups.values() if len(variants) > 1]
    conflicts = sum(any(len(actions) > 1 for actions in variants.values()) for variants in groups.values())
    changes = sum(len(set.union(*variants.values())) > 1 for variants in repeats)
    return {"subtasks": len(rows), "unique_task_only_states": len(groups),
            "task_states_seen_under_multiple_contexts": len(repeats),
            "task_states_with_label_change_across_contexts": changes,
            "task_states_with_conflicting_labels_at_identical_full_input": conflicts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    report = {"scope": "normalized exact-state diagnostic over long train and validation only"}
    for split in ("train", "validation"):
        source, digest = pair(Path("data-v3-long") / f"{split}.jsonl")
        rows = [item for row in source for item in project(row, split, tokenizer, include_components=True)]
        report[split] = {**inspect(rows), "input_sha256": digest}
    rows = paired_rows(tokenizer)
    report["authored_context_panel"] = inspect(rows)
    if report["authored_context_panel"]["task_states_with_label_change_across_contexts"] != 8:
        raise ValueError("The positive coverage check must observe all eight authored pairs")
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
