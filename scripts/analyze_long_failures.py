"""Slice long-validation misses by intended execution and original input shape."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--validation", type=Path, default=Path("data-v3-long/validation.jsonl"))
    parser.add_argument("--batch-size", default="8")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result_bytes = args.results.read_bytes()
    validation_bytes = args.validation.read_bytes()
    frozen_sha = hashlib.sha256(validation_bytes).hexdigest()
    run = json.loads(result_bytes)
    if run["data_sha256"] != frozen_sha or run["data_split"] != "validation" or run["smoke"]:
        raise ValueError("Expected a complete run on the same validation input")
    expected = {row["id"]: row for row in map(json.loads, validation_bytes.splitlines())}
    stats = defaultdict(Counter)
    for request in run["runs"][args.batch_size]["requests"]:
        original = expected.pop(request["id"])
        if original["split"] != "validation":
            raise ValueError("Non-validation row")
        gold = {task["subtask_id"]: task for task in original["subtasks"]}
        for output in request["tasks"]:
            task = gold.pop(output["subtask_id"])
            if output["gold_action"] != task["gold_action"]:
                raise ValueError("Gold action drift")
            groups = (f"execution:{task['expected_execution']}",
                      f"token_bucket:{original['target_token_bucket']}",
                      f"background:{original['background_placement']}")
            for group in groups:
                stats[group]["total"] += 1
                stats[group]["correct"] += output["final_action"] == task["gold_action"]
                stats[group][f"{task['gold_action']}->{output['final_action']}"] += 1
        if gold:
            raise ValueError("Missing task outcome")
    if expected:
        raise ValueError("Missing request outcome")
    report = {"checkpoint": run["checkpoint"], "device": run["device"], "batch_size": int(args.batch_size),
              "manifest": {"validation_sha256": frozen_sha, "results_sha256": hashlib.sha256(result_bytes).hexdigest()},
              "slices": dict(sorted(stats.items()))}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
