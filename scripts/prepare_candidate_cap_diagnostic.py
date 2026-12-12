"""Freeze a draft paired cap diagnostic from verified public development evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from enterprise_router import paired_screen_next as nine
from enterprise_router import public_screen_v4b_batch_quality as four
from enterprise_router.public_benchmark_protocol import sha


def select(four_rows, nine_rows, requests):
    right = {row["request_id"]: row for row in nine_rows}
    choices = {}
    for small in four_rows:
        key = small["request_id"]
        large = right.pop(key)
        source = small["source_id"]
        kinds = (small["failure_type"], large["failure_type"])
        if kinds == ("truncation", "truncation"):
            group = "both_truncated"
        elif kinds == ("strict_mismatch", "strict_mismatch"):
            group = "both_complete_strict_mismatch"
        elif small["pass"] and large["pass"]:
            group = "both_pass"
        else:
            continue
        choices.setdefault((group, source), []).append((small, large, requests[key]))
    if right:
        raise ValueError("Unpaired candidate outcomes")
    quotas = {
        ("both_truncated", "gsm8k"): 4, ("both_truncated", "ifeval"): 2,
        ("both_complete_strict_mismatch", "bbh"): 2,
        ("both_complete_strict_mismatch", "ifeval"): 1,
        **{("both_pass", source): 1 for source in ("bbh", "gsm8k", "ifeval")},
    }
    selected = []
    for (group, source), count in quotas.items():
        ranked = sorted(choices[(group, source)], key=lambda pair: hashlib.sha256(
            ("candidate-cap-diagnostic-v1:" + pair[0]["request_sha256"]).encode()
        ).digest())
        if len(ranked) < count:
            raise ValueError(f"Not enough cases: {group}/{source}")
        for left, right, request in ranked[:count]:
            old = request["max_new_tokens"]
            new = 1024 if source == "gsm8k" else old * 2
            if new <= old:
                raise ValueError("Draft must increase the cap in both treatment and control strata")
            selected.append({
                "request_id": left["request_id"], "request_sha256": left["request_sha256"],
                "source": source, "stratum": group, "old_cap": old, "new_cap": new,
                "recorded_input_tokens": {row["candidate"]: row["usage"]["input_tokens"] for row in (left, right)},
            })
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    evidence = root / "reports/evidence"
    dataset = root / "data/candidate-router-v1/public-screen-v1"
    small = evidence / "public-screen-v4b-batch8-4b-quality-v1"
    large = evidence / "paired-screen-next-v1/run"
    _, small_rows = four.load_evidence(small, dataset, evidence / "public-screen-v4-batch8-4b-feasibility-v1")
    _, large_rows = nine.load_evidence(large, dataset, small, evidence / "public-screen-v5b-batch8-9b-feasibility-v1")
    upstream = {label: json.loads((path / "plan.json").read_text())
                for label, path in (("4b", small), ("9b", large))}
    requests = {row["request_id"]: row for row in upstream["9b"]["requests"]}
    selected = select(small_rows, large_rows, requests)
    cells = [
        {"request_id": row["request_id"], "candidate": name, "arm": arm, "max_new_tokens": row[f"{arm}_cap"]}
        for name in upstream for arm in ("old", "new") for row in selected
    ]
    if len(cells) != 48 or any(
        row["recorded_input_tokens"][name] + row["new_cap"] > plan["engine"]["max_model_len"]
        for row in selected for name, plan in upstream.items()
    ):
        raise ValueError("Draft capacity or cell count is invalid")
    report = {
        "version": "candidate-cap-diagnostic-v1-draft",
        "execution_authorized": False, "training_ready": False,
        "requirements_before_execution": ["human adjudication of joint failures",
                                          "device budget and exact batch schedule approval"],
        "counterfactual": "fresh old-cap and larger-cap runs with identical memberships and runtime",
        "decision_rule": {"both_truncated_requests": 6, "min_new_saves": 5,
                          "requires_old_cap_control_failure": True, "report_control_status_changes": True},
        "frozen_artifacts": {name: {f: sha(path / f) for f in ("plan.json", "outcomes.jsonl")}
                             for name, path in (("4b", small), ("9b", large))},
        "strata": Counter(row["stratum"] for row in selected), "cases": selected, "cells": cells,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
