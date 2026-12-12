"""Fit the lexical control on exactly the staged long-only candidate inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from enterprise_router.train import candidate_partitions
from project_long_training import project
from validate_context_pair_training import FRESH_CASES, measure
from validate_contextual_readout import paired_rows
from validate_long_direct_panel import panel
from validate_text_baselines import fit_naive_bayes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    staged = candidate_partitions(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    supplemental = []
    for row in panel(tokenizer):
        identity = row["id"]
        metadata = {"request_id": identity, "group_id": identity, "conversation_id": identity,
                    "domain": "supplemental", "split": "validation"}
        supplemental.extend(project({**row, **metadata}, "validation", tokenizer))
    evaluation = {"long": staged["validation"], "supplemental_direct": supplemental,
                  "observed_pairs": paired_rows(tokenizer), "fresh_pairs": paired_rows(tokenizer, cases=FRESH_CASES)}
    report = {"scope": "long-only lexical train and synthetic development controls", "device": "cpu",
              "train_rows": len(staged["train"]), "input_sha256": {
                  split: hashlib.sha256((args.data_dir / f"{split}.jsonl").read_bytes()).hexdigest() for split in staged
              }, "results": {}}
    for name, binary in (("counts", False), ("binary", True)):
        model = fit_naive_bayes(staged["train"], binary=binary)
        report["results"][name] = measure(evaluation, lambda _, rows: [model(row["state"]) for row in rows])
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
