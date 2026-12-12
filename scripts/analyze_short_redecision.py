"""Measure the development headroom of E3 and lexical predictions together."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from enterprise_router.protocol import final_action_metrics, gate_results
from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from enterprise_router.public_benchmark_protocol import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-comparison", required=True, type=Path)
    parser.add_argument("--text-baselines", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    comparison = json.loads(args.e3_comparison.read_text())
    baseline = json.loads(args.text_baselines.read_text())
    if comparison["split"] != "validation" or comparison["sha256"] != baseline["input_sha256"]["validation"]:
        raise ValueError("Different validation inputs")
    e3, = [row for row in comparison["results"] if Path(row["model"]).name == "e3-v3-seed73-rebuild"]
    lexical = {row["id"]: row for row in baseline["predictions"]}
    records = []
    for row in e3["predictions"]:
        aux = lexical.pop(row["id"])
        if row["gold"] != aux["gold"]:
            raise ValueError("Gold label drift")
        first, second = row["raw_action"], aux["char_nb"]
        changed = {first, second} == {"skip", "clarify"}
        records.append({"id": row["id"], "gold_action": row["gold"], "e3": first, "char_nb": second,
                        "final_action": second if changed else first, "overridden": changed,
                        "oracle_correct": row["gold"] in (first, second),
                        "fallback_used": True})
    if lexical or not records:
        raise ValueError("Incomplete prediction pairing")
    metrics = final_action_metrics(records)
    result = {
        "scope": "post-hoc development diagnostic on validation; auxiliary classification applied to all rows",
        "rule": "Keep E3 except for skip/clarify disagreements, where the lexical prediction wins",
        "input_artifacts": {"e3_sha256": sha(args.e3_comparison), "lexical_sha256": sha(args.text_baselines)},
        "rows": len(records), "overrides": sum(row["overridden"] for row in records),
        "oracle_correct": sum(row["oracle_correct"] for row in records),
        "metrics": metrics, "gates_counting_auxiliary_as_secondary": gate_results(metrics, POLICY_THRESHOLDS),
        "predictions": records,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
