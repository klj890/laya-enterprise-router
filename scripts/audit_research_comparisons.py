"""Recompute paired development comparisons from frozen references and archived outcomes."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from time import perf_counter

from enterprise_router.protocol import cluster_bootstrap_interval, wilson_interval
from audit_routing_development_gates import audit, bind, read, reference_rows
from replay_candidate_baselines import replay_archive


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/evidence"
REBUILD = EVIDENCE / "e3-mps-rebuild-2026-11-29"
ROUTING_FILES = {
    "rebuild": (REBUILD / "short-validation-comparison.json", REBUILD / "long-validation-comparison.json"),
    "mixed": tuple(EVIDENCE / f"long-mixed-training-2026-11-29/{name}-validation.json" for name in ("short", "long")),
    "coverage": tuple(EVIDENCE / f"long-coverage-training-2026-11-29/{name}-validation.json" for name in ("short", "long")),
}


def group_interval(families, values, *, bounded=True):
    result = cluster_bootstrap_interval([
        {"scenario_family_id": family, "numerator": value, "denominator": 1}
        for family, value in zip(families, values, strict=True)
    ], bounded=bounded)
    if result["status"] == "ok" and result["lower"] == result["upper"]:
        result.update(status="degenerate_resampling", lower=None, upper=None)
    return result


def paired(families, before, after):
    changes = [int(right) - int(left) for left, right in zip(before, after, strict=True)]
    gained, lost = changes.count(1), changes.count(-1)
    result = {"gained": gained, "lost": lost,
              "paired_delta": group_interval(families, changes, bounded=False)}
    if len(set(families)) == len(families):
        # Exact two-sided binomial tail on discordant pairs. Short rows come
        # in families, so the request-level test is omitted for that panel.
        discordant = gained + lost
        probability = sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1)) / 2**discordant
        result["mcnemar_exact_two_sided_descriptive_p"] = min(1.0, 2 * probability)
    return result


def short_actions(run, reference):
    if run["truncated_rows"] != 0:
        raise ValueError("This comparison requires fully observed short inputs")
    actions = []
    for gold, row in bind(reference, run["predictions"], "Short request"):
        if row["gold"] != gold["label"] or row["raw_action"] not in ("retrieve", "skip", "clarify"):
            raise ValueError(f"Invalid short action evidence: {gold['id']}")
        actions.append(row["raw_action"])
    return actions


def routing():
    short_runs, long_runs, digests, identity = {}, {}, {}, {}
    all_short = all_long = None
    for name, (short_path, long_path) in ROUTING_FILES.items():
        short, short_sha = read(short_path)
        long, long_sha = read(long_path)
        short_ref = reference_rows(ROOT / "data-v3/validation.jsonl", short["sha256"])
        long_ref = reference_rows(ROOT / "data-v3-long/validation.jsonl", long["data_sha256"])
        audited = audit(short, long, short_ref, long_ref)
        digests[name] = {"short_evidence_sha256": short_sha, "long_evidence_sha256": long_sha,
                         "short_data_sha256": short["sha256"], "long_data_sha256": long["data_sha256"]}
        identity[name] = audited["checkpoint_identity"]["status"]
        if all_short is not None and (all_short != short_ref or all_long != long_ref):
            raise ValueError("Archived runs used different validation requests")
        all_short, all_long = short_ref, long_ref
        if name == "rebuild":
            short_runs.update((key, short_actions(run, short_ref)) for key, run in
                              zip(("run-3", "rebuild-e1", "rebuild-e3"), short["results"], strict=True))
        else:
            upstream, candidate = short["results"]
            if short_actions(upstream, short_ref) != short_runs["rebuild-e3"]:
                raise ValueError("The archived E3 control disagrees across short runs")
            short_runs[name] = short_actions(candidate, short_ref)
        long_runs["rebuild-e3" if name == "rebuild" else name] = [
            row["complete"] for _, row in bind(long_ref, long["runs"]["8"]["requests"], "Long request")]

    control, control_sha = read(REBUILD / "frozen-control-comparison.json")
    if control["split"] != "validation" or control["sha256"] != digests["rebuild"]["short_data_sha256"]:
        raise ValueError("The frozen-encoder control used a different short reference")
    frozen, unfrozen = control["results"]
    if short_actions(unfrozen, all_short) != short_runs["rebuild-e3"]:
        raise ValueError("The matched-unfreezing archive disagrees with the archived E3 actions")
    short_runs["seed73-frozen-control"] = short_actions(frozen, all_short)
    frozen_nll, unfrozen_nll = (row["validation_nll_at_temperature_1"] for row in (frozen, unfrozen))
    digests["seed73-frozen-control"] = {"short_evidence_sha256": control_sha, "short_data_sha256": control["sha256"]}

    short_gold = [row["label"] for row in all_short]
    short_families = [row["scenario_family_id"] for row in all_short]
    short_correct = {key: [gold == pick for gold, pick in zip(short_gold, actions, strict=True)]
                     for key, actions in short_runs.items()}
    short_absolute = {}
    for key, correct in short_correct.items():
        short_absolute[key] = {"accuracy": wilson_interval(sum(correct), len(correct)), "by_action": {}}
        for action in ("retrieve", "skip", "clarify"):
            results = [ok for gold, ok in zip(short_gold, correct, strict=True) if action == gold]
            short_absolute[key]["by_action"][action] = wilson_interval(sum(results), len(results))
    short_pairs = (("run-3", "rebuild-e3"), ("rebuild-e1", "rebuild-e3"), ("seed73-frozen-control", "rebuild-e3"),
                   ("rebuild-e3", "mixed"), ("mixed", "coverage"))
    short_paired = {f"{first}_to_{second}": paired(short_families, short_correct[first], short_correct[second])
                    for first, second in short_pairs}

    long_absolute = {name: {} for name in long_runs}
    long_paired = {}
    for bucket in ("all", "2", "4", "8"):
        indexes = [i for i, row in enumerate(all_long) if bucket in ("all", str(row["gold_subtask_count"]))]
        families = [all_long[i]["scenario_family_id"] for i in indexes]
        outcomes = {name: [hits[i] for i in indexes] for name, hits in long_runs.items()}
        for name, hits in outcomes.items():
            long_absolute[name][bucket] = group_interval(families, hits)
        long_paired[bucket] = {f"{first}_to_{second}": paired(families, outcomes[first], outcomes[second])
                               for first, second in (("rebuild-e3", "mixed"), ("mixed", "coverage"))}
    return {"source_hashes": digests, "checkpoint_identity_by_archive": identity,
            "short": {"absolute": short_absolute, "paired": short_paired,
                      "matched_seed73_nll": {"frozen": frozen_nll, "last_encoder_layer_unfrozen": unfrozen_nll}},
            "long": {"absolute": long_absolute, "paired": long_paired}}


def public_candidates():
    archived = replay_archive(ROOT)
    paths = {"4b": EVIDENCE / "public-screen-v4b-batch8-4b-quality-v1/outcomes.jsonl",
             "9b": EVIDENCE / "paired-screen-next-v1/run/outcomes.jsonl"}
    candidates = {}
    for model, path in paths.items():
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != archived["outcomes_sha256"][model]:
            raise ValueError("Public candidate archive changed after checker replay")
        candidates[model] = list(map(json.loads, raw.splitlines()))
    aligned = bind([{**row, "id": row["request_id"]} for row in candidates["4b"]],
                   [{**row, "id": row["request_id"]} for row in candidates["9b"]], "Public candidates")
    return {"hashes": archived["outcomes_sha256"], "strict_counts": archived["strict_pass_count"],
            "paired_4b_to_9b": paired([left["family_id"] for left, _ in aligned],
                                      [left["pass"] for left, _ in aligned], [right["pass"] for _, right in aligned]),
            "scope": archived["scope"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    started = perf_counter()
    report = {"scope": "retrospective synthetic validation and public screening comparisons; no new model inference",
              "statistics": "short Wilson intervals; signed paired scenario-family bootstrap; descriptive McNemar for singleton families",
              "routing": routing(), "public_candidates": public_candidates()}
    report.update(device=f"CPU ({platform.machine()})", total_replay_seconds=round(perf_counter() - started, 3))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
