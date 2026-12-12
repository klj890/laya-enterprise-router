"""Measure bounded retrieval recovery using the same scoped index and verifiers."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import json
from time import perf_counter

from transformers import AutoTokenizer

from enterprise_router.replay_metrics import summarize_replays
from validate_crossed_evidence_relevance import digest
from validate_scoped_retrieval_grounding import make_cases, panel_sha256, run_case


FAULTS = ("timeout_once", "partial_once", "persistent_timeout")
METHODS = ("no_retry", "one_retry_diagnostic", "bounded_request_rate")


def panel_with_failures(original):
    expanded = list(original)
    for case in original:
        if case["variant"] != "complete":
            continue
        documents = tuple(replace(doc, valid_until=50) if doc.doc_id.startswith("m-current-") else doc
                          for doc in case["docs"])
        statuses, answers = list(case["statuses"]), list(case["answers"])
        if len(case["texts"]) == 8:
            statuses[5] = "completed"
            answers[5] = dict(answers[4])
        for fault in FAULTS:
            expanded.append({**case, "id": f"{case['id']}:{fault}", "variant": fault, "docs": documents,
                             "retrieval_fault": fault, "statuses": statuses, "answers": answers})
    return sorted(expanded, key=lambda case: digest(("retrieval-retry-admission-v1", case["id"])))


def evaluate(tokenizer, cases, method, request_limit):
    groups = defaultdict(list)
    results = []
    matched = {}
    used = 0
    start = perf_counter()
    for case in cases:
        permitted = method == "one_retry_diagnostic" or (method == "bounded_request_rate" and used < request_limit)
        _, report = run_case(case, tokenizer, "complete_scoped", include_trace=True,
                             validate_in_retrieval=True, max_retrieval_retries=int(permitted))
        used += report["retrieval_attempts"] > report["retrieval_calls"]
        matched[case["id"]] = (report["retrieval_attempts"] > report["retrieval_calls"], report["exact_outcome"])
        groups[case["variant"]].append(report)
        results.append(report)
    combined = summarize_replays(results)
    combined["warm_batch_total_ms"] = round((perf_counter() - start) * 1000, 2)
    slices = {}
    for key, rows in groups.items():
        metrics = summarize_replays(rows)
        slices[key] = {
            "exact_request_outcomes": metrics["exact_request_outcomes"],
            "executions": {field: metrics["executions"][field] for field in
                           ("retrieval_retries", "required_retrieval_verified_correct", "unfinished_subtasks")},
        }
    for protected in ("body_drift", "generation_value_drift", "missing_field", "missing_trusted_lookup", "conflict_beyond_top2"):
        if slices[protected]["executions"]["retrieval_retries"]:
            raise ValueError(f"Policy retried a nontransient condition: {protected}")
    if method == "bounded_request_rate" and used > request_limit:
        raise ValueError("Retry budget exceeded the frozen request limit")
    return {"overall": combined, "by_variant": slices}, matched


def paired_capacity(matched, cap):
    baseline, diagnostic, bounded = (matched[method] for method in METHODS)
    eligible = {key for key, (retried, _) in diagnostic.items() if retried}
    recoverable = {key for key, (_, passed) in diagnostic.items() if passed and not baseline[key][1]}
    regressed = {key for key, (_, passed) in diagnostic.items() if not passed and baseline[key][1]}
    observed = {key for key, (_, passed) in bounded.items() if passed and not baseline[key][1]}
    if (baseline.keys() != diagnostic.keys() or baseline.keys() != bounded.keys()
            or not recoverable <= eligible or regressed or not observed <= recoverable
            or any(passed != (diagnostic[key][1] if retried else baseline[key][1])
                   for key, (retried, passed) in bounded.items())):
        raise ValueError("Retry capacity comparison mixed incompatible outcomes")
    start = sum(passed for _, passed in baseline.values())
    budget = min(len(eligible), cap)
    return {
        "eligible_requests": len(eligible), "diagnostically_recoverable_requests": len(recoverable),
        "observed_recovered_requests_under_cap": len(observed),
        "baseline_exact_requests": start, "best_exact_requests_under_cap": start + min(budget, len(recoverable)),
        "expected_additional_exact_under_uniform_eligible_order": budget * len(recoverable) / len(eligible) if eligible else None,
        "scope": "counterfactual bound on these paired replays; no selection policy is given their reference outcomes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("checkpoints/run-3/tokenizer"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    source = list(make_cases())
    cases = panel_with_failures(source)
    cap = len(cases) // 10
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    cold_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    run_case(cases[0], tokenizer, "complete_scoped", include_trace=True, validate_in_retrieval=True)
    first_ms = (perf_counter() - start) * 1000
    evaluated = {method: evaluate(tokenizer, cases, method, cap) for method in METHODS}
    results = {key: outcome for key, (outcome, _) in evaluated.items()}
    capacity = paired_capacity({key: matches for key, (_, matches) in evaluated.items()}, cap)
    baseline, diagnostic = (results[key]["by_variant"] for key in METHODS[:2])
    for fault in ("timeout_once", "partial_once"):
        if (baseline[fault]["exact_request_outcomes"]["numerator"] != 0
                or diagnostic[fault]["exact_request_outcomes"]["numerator"] != diagnostic[fault]["exact_request_outcomes"]["denominator"]):
            raise ValueError("Recoverable fault did not recover under the one-retry diagnostic")
    for fault in ("persistent_timeout", "lost_conflicting_result"):
        if diagnostic[fault]["exact_request_outcomes"]["numerator"]:
            raise ValueError("Retry incorrectly hid persistent failure or conflicting evidence")
    report = {
        "scope": "synthetic offline retrieval retries on the same authorized snapshot and verifiers; no provider calls",
        "device": "cpu", "precision": None, "cold_tokenizer_load_ms": round(cold_ms, 2), "cold_first_replay_ms": round(first_ms, 2),
        "source_panel_sha256": panel_sha256(source), "recovery_panel_sha256": panel_sha256(cases),
        "requests": len(cases), "subtasks": sum(len(case["texts"]) for case in cases),
        "request_cap": cap, "cap_policy": "at most floor(n/10) requests retry in precomputed hash order; synthetic transport cap",
        "results": results, "paired_recovery_capacity": capacity,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
