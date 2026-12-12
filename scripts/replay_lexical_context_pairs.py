"""Replay the existing lexical control on the same authored context pairs."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from validate_contextual_readout import PAIR_CASES, pair_metrics, paired_rows
from validate_lexical_routing import development_sets
from validate_text_baselines import fit_naive_bayes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, _, metadata = development_sets(tokenizer, augment=True)
    rows = paired_rows(tokenizer)
    report = {"scope": "CPU lexical development control on the same authored context pairs",
              "context_pairs_sha256": hashlib.sha256(json.dumps(PAIR_CASES, ensure_ascii=False).encode()).hexdigest(),
              **metadata, "results": {}}
    for binary in (False, True):
        model = fit_naive_bayes(corpora["mixed_augmented"], binary=binary)
        report["results"]["binary" if binary else "counts"] = pair_metrics(rows, [model(row["state"]) for row in rows])
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
