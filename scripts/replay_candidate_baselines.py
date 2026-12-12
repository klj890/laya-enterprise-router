"""Replay fixed, rule, random and oracle policies on verified development outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from enterprise_router import paired_screen_next as nine
from enterprise_router import public_screen_v4b_batch_quality as four
from enterprise_router.public_benchmark_protocol import sha


def replay(four_rows, nine_rows):
    def indexed(rows, candidate):
        index = {}
        for row in rows:
            key = row["request_id"]
            if key in index or row["candidate"] != candidate or row["status"] != "succeeded" or type(row["pass"]) is not bool:
                raise ValueError(f"Invalid or duplicate outcome for {candidate}: {key}")
            index[key] = row
        return index

    small = indexed(four_rows, "4b")
    large = indexed(nine_rows, "9b")
    if not small or small.keys() != large.keys():
        raise ValueError("Candidate matrix is incomplete")
    passes = Counter()
    choices = Counter()
    by_source = {}
    for key, left in small.items():
        right = large[key]
        if any(left[field] != right[field] for field in ("source_id", "request_sha256", "family_id", "split")):
            raise ValueError(f"Outcome provenance differs: {key}")
        source = left["source_id"]
        source_metrics = by_source.setdefault(source, Counter())
        source_metrics["requests"] += 1
        random_small = hashlib.sha256(f"candidate-replay-v1:42:{key}".encode()).digest()[0] < 128
        rule_small = source == "ifeval"
        chosen = {
            "fixed_4b": left, "fixed_9b": right,
            "source_rule": left if rule_small else right,
            "random_seed_42": left if random_small else right,
        }
        for policy, outcome in chosen.items():
            choices[policy] += outcome["candidate"] == "4b"
            passes[policy] += outcome["pass"]
            source_metrics[policy] += outcome["pass"]
        passes["oracle"] += left["pass"] or right["pass"]
        source_metrics["oracle"] += left["pass"] or right["pass"]
    return {"requests": len(small), "strict_pass_count": dict(passes),
            "four_b_selections": dict(choices), "per_source": by_source,
            "uniform_random_expected_pass_count": (passes["fixed_4b"] + passes["fixed_9b"]) / 2,
            "oracle_gate": {"required_rate": .80, "passed": passes["oracle"] / len(small) >= .80}}


def replay_archive(root):
    dataset = root / "data/candidate-router-v1/public-screen-v1"
    evidence = root / "reports/evidence"
    four_path = evidence / "public-screen-v4b-batch8-4b-quality-v1"
    nine_path = evidence / "paired-screen-next-v1/run"
    _, four_rows = four.load_evidence(four_path, dataset, evidence / "public-screen-v4-batch8-4b-feasibility-v1")
    _, nine_rows = nine.load_evidence(nine_path, dataset, four_path, evidence / "public-screen-v5b-batch8-9b-feasibility-v1")
    return {
        **replay(four_rows, nine_rows),
        "scope": "retrospective CPU replay of frozen public screening_dev, batch-8 outcome labels",
        "source_rule": "4B for IFEval, 9B for other sources; retrospective comparator",
        "outcomes_sha256": {"4b": sha(four_path / "outcomes.jsonl"), "9b": sha(nine_path / "outcomes.jsonl")},
        "cost": None, "online_latency": None, "training_ready": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = replay_archive(Path(__file__).resolve().parents[1])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
