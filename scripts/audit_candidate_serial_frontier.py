"""Replay exact quality and resident latency trade-offs for the archived C=1 panel."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from enterprise_router.paired_serial_latency import load_evidence
from enterprise_router.public_benchmark_protocol import sha


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/evidence"


def align(outcomes):
    pairs = {}
    for row in outcomes:
        key = row["request_id"]
        by_candidate = pairs.setdefault(key, {})
        candidate = row["candidate"]
        if candidate in by_candidate or row["status"] != "succeeded" or type(row["pass"]) is not bool:
            raise ValueError(f"Invalid serial outcome: {candidate}/{key}")
        by_candidate[candidate] = row
    result = []
    for key, pair in pairs.items():
        if set(pair) != {"4b", "9b"}:
            raise ValueError(f"Both candidates are required for every request: {key}")
        small, large = pair["4b"], pair["9b"]
        if any(small[field] != large[field] for field in ("request_sha256", "source_id", "family_id", "split")):
            raise ValueError(f"Serial request identity drift: {key}")
        result.append((small, large))
    return result


def allocation(pairs, pick):
    rows = [pair[choice] for pair, choice in zip(pairs, pick, strict=True)]
    baseline = [small["pass"] for small, _ in pairs]
    latencies = [row["timing"]["total_ms"] for row in rows]
    return {"strict_pass": sum(row["pass"] for row in rows),
            "baseline_passes_lost": sum(ok and not row["pass"] for ok, row in zip(baseline, rows, strict=True)),
            "new_passes": sum(not ok and row["pass"] for ok, row in zip(baseline, rows, strict=True)),
            "total_ms_sum": sum(latencies), "total_ms_median": median(latencies),
            "ttft_ms_median": median(row["timing"]["ttft_ms"] for row in rows),
            "nine_b_calls": sum(pick), "input_tokens": sum(row["usage"]["input_tokens"] for row in rows),
            "output_tokens": sum(row["usage"]["output_tokens"] for row in rows)}


def frontier(pairs):
    size = len(pairs)
    if not 0 < size <= 12:
        raise ValueError("Exact enumeration is scoped to the frozen panel of at most 12 requests")
    alternatives = [allocation(pairs, pick) for pick in product((0, 1), repeat=size)]
    baseline = allocation(pairs, [0] * size)
    slow = allocation(pairs, [1] * size)
    source = allocation(pairs, [int(small["source_id"] != "ifeval") for small, _ in pairs])

    def rank(row):
        return row["total_ms_sum"], -row["strict_pass"], row["nine_b_calls"]

    ceiling = max(row["strict_pass"] for row in alternatives)
    by_floor = {str(floor): min((row for row in alternatives if row["strict_pass"] >= floor), key=rank)
                for floor in range(ceiling + 1)}
    protected = [row for row in alternatives if row["baseline_passes_lost"] == 0]
    return {"requests": size, "allocations_examined": len(alternatives), "maximum_quality_passes": ceiling,
            "fixed_4b": baseline, "fixed_9b": slow, "source_rule": source, "fastest_any_quality": by_floor["0"],
            "fastest_preserving_4b_passes": min(protected, key=rank),
            "fastest_matching_4b_pass_count": by_floor[str(baseline["strict_pass"])],
            "fastest_maximum_quality": by_floor[str(ceiling)], "latency_minimum_by_pass_count_floor": by_floor}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    started = perf_counter()
    source = EVIDENCE / "paired-serial-latency-v1/run"
    run, outcomes = load_evidence(source, ROOT / "data/candidate-router-v1/public-screen-v1",
                                  EVIDENCE / "public-screen-v4b-batch8-4b-quality-v1",
                                  EVIDENCE / "paired-screen-next-v1/run",
                                  EVIDENCE / "public-screen-v5b-batch8-9b-feasibility-v1")
    results = frontier(align(outcomes))
    if (results["requests"], results["fixed_4b"]["strict_pass"], results["fixed_9b"]["strict_pass"]) != (12, 9, 8):
        raise ValueError("The serial quality records differ from the archived run")
    report = {"scope": "retrospective oracle allocations on 12 public screening requests; no new model generation",
              "recorded_timing_scope": run["timing_scope"], "serial_run_wall_seconds": run["wall_seconds"],
              "source_sha256": {name: sha(source / name) for name in ("plan.json", "run.json", "outcomes.jsonl")},
              "measured_cost": None, "online_latency": None, "replay_device": "cpu",
              "replay_seconds": perf_counter() - started, "results": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
