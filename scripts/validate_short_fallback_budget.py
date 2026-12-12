"""Replay a bounded short-request fallback on grouped synthetic development folds."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from audit_research_comparisons import paired, short_actions
from audit_routing_development_gates import bind, read, reference_rows
from enterprise_router.policy_v3 import POLICY_THRESHOLDS
from enterprise_router.protocol import final_action_metrics, gate_results
from enterprise_router.runtime import LABELS, check_partition_isolation, read_rows
from validate_rag_development_calibration import FOLDS, assign
from validate_text_baselines import fit_naive_bayes


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data-v3"
EVIDENCE = ROOT / "reports/evidence"
E3_NAME = "e3-v3-seed73-rebuild"
ELIGIBLE = frozenset(("skip", "clarify"))
FALLBACK_LIMIT = POLICY_THRESHOLDS["fallback_rate"]["maximum"]


def key(state, first):
    users = [turn["content"] for turn in state if turn["role"] == "user"]
    return first, len(users) > 1, len(users[-1]) >= 64


def override(first, second):
    return second if {first, second} == ELIGIBLE else first


def fit_gain(indexes, features, gains):
    by_action, by_bucket = defaultdict(list), defaultdict(list)
    for index in indexes:
        feature = features[index]
        by_action[feature[0]].append(gains[index])
        by_bucket[feature].append(gains[index])

    def estimate(feature):
        action_values = by_action[feature[0]]
        prior = sum(action_values) / len(action_values) if action_values else 0
        values = by_bucket[feature]
        return (sum(values) + 4 * prior) / (len(values) + 4)

    return estimate


def replay(rows, e3, archived_aux, auxiliary):
    folds = assign(rows)
    gold = [row["label"] for row in rows]
    states = [row["state"] for row in rows]
    features = [key(state, action) for state, action in zip(states, e3, strict=True)]
    tie = [sha256(json.dumps(state, sort_keys=True, ensure_ascii=False).encode()).hexdigest() for state in states]
    if len(set(tie)) != len(tie):
        raise ValueError("Identical states cannot be independently ranked")
    all_actions = [override(first, second) for first, second in zip(e3, archived_aux, strict=True)]
    gains = [int(after == label) - int(before == label)
             for label, before, after in zip(gold, e3, all_actions, strict=True)]
    selections = {"state_metadata_gate": [], "state_hash_control": [], "perfect_triage_upper_bound": []}
    fold_results = []
    for fold in range(FOLDS):
        fitting = [index for index, value in enumerate(folds) if value != fold and e3[index] in ELIGIBLE]
        evaluated = [index for index, value in enumerate(folds) if value == fold]
        budget = int(len(evaluated) * FALLBACK_LIMIT)
        estimate = fit_gain(fitting, features, gains)
        eligible = [index for index in evaluated if e3[index] in ELIGIBLE]
        chosen = {
            "state_metadata_gate": sorted(eligible, key=lambda index: (-estimate(features[index]), tie[index]))[:budget],
            "state_hash_control": sorted(eligible, key=lambda index: tie[index])[:budget],
            "perfect_triage_upper_bound": sorted((index for index in eligible if gains[index] > 0),
                                                  key=lambda index: tie[index])[:budget],
        }
        for arm, indexes in chosen.items():
            selections[arm].extend(indexes)
        fold_results.append({"fold": fold, "scored_rows": len(evaluated), "eligible_fit_rows": len(fitting),
                             "secondary_call_limit": budget,
                             "eligible_rows": len(eligible),
                             "positive_repairs": dict(Counter(gold[index] for index in eligible if gains[index] > 0)),
                             "calls_by_arm": {name: len(indexes) for name, indexes in chosen.items()}})

    def score(actions, called):
        metrics = final_action_metrics([
            {"gold_action": label, "final_action": action, "fallback_used": index in called}
            for index, (label, action) in enumerate(zip(gold, actions, strict=True))
        ])
        return {"correct": sum(label == action for label, action in zip(gold, actions, strict=True)),
                "secondary_calls": len(called), "overrides": sum(e3[i] != actions[i] for i in called),
                "gained": sum(gains[i] == 1 for i in called), "lost": sum(gains[i] == -1 for i in called),
                "metrics": metrics, "gates": gate_results(metrics, POLICY_THRESHOLDS)}

    arms = {"historical_raw_e3": score(e3, set()),
            "unbounded_archived_fallback": score(all_actions, set(range(len(rows))))}
    bounded_hits = {}
    for arm, indexes in selections.items():
        actions = e3.copy()
        for index in indexes:
            if arm == "perfect_triage_upper_bound":
                decision = archived_aux[index]
            else:
                decision = auxiliary(states[index])
                if decision != archived_aux[index]:
                    raise ValueError("Executed auxiliary prediction differs from the archived model replay")
            actions[index] = override(e3[index], decision)
        arms[arm] = score(actions, set(indexes))
        if arm != "perfect_triage_upper_bound":
            bounded_hits[arm] = [label == action for label, action in zip(gold, actions, strict=True)]
    families = [row["scenario_family_id"] for row in rows]
    raw_hits = [label == action for label, action in zip(gold, e3, strict=True)]
    pairs = {f"historical_raw_e3_to_{arm}": paired(families, raw_hits, hits) for arm, hits in bounded_hits.items()}
    pairs["state_hash_control_to_state_metadata_gate"] = paired(
        families, bounded_hits["state_hash_control"], bounded_hits["state_metadata_gate"],
    )
    return arms, fold_results, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    started = perf_counter()
    comparison, e3_sha = read(EVIDENCE / "e3-mps-rebuild-2026-11-29/short-validation-comparison.json")
    archived, aux_sha = read(EVIDENCE / "short-text-baselines-2026-11-29.json")
    manifest, _ = read(DATA / "manifest.json")
    hashes = {split: manifest["sha256"][split] for split in ("train", "validation")}
    if (manifest["synthetic"] is not True or archived["input_sha256"] != hashes
            or comparison["split"] != "validation" or comparison["sha256"] != hashes["validation"]):
        raise ValueError("Expected the frozen synthetic train and validation inputs")
    train_path = DATA / "train.jsonl"
    if sha256(train_path.read_bytes()).hexdigest() != hashes["train"]:
        raise ValueError("Frozen auxiliary training data differs")
    train = read_rows(train_path, "train")
    rows = reference_rows(DATA / "validation.jsonl", hashes["validation"])
    check_partition_isolation({"train": train, "validation": rows})
    e3, = [trial for trial in comparison["results"] if Path(trial["model"]).name == E3_NAME]
    first_actions = short_actions(e3, rows)
    second_actions = []
    for row, trial in bind(rows, archived["predictions"], "Auxiliary predictions"):
        if row["label"] != trial["gold"] or trial["char_nb"] not in LABELS:
            raise ValueError("Invalid archived auxiliary prediction")
        second_actions.append(trial["char_nb"])
    arms, folds, pairs = replay(rows, first_actions, second_actions, fit_naive_bayes(train))
    report = {"scope": "grouped replay on previously observed synthetic development validation",
              "device": "cpu", "train_rows": len(train), "validation_rows": len(rows),
              "validation_families": len({row["scenario_family_id"] for row in rows}),
              "data_sha256": hashes, "e3_prediction_archive_sha256": e3_sha, "auxiliary_archive_sha256": aux_sha,
              "secondary_call_limit_fraction": FALLBACK_LIMIT,
              "selector": "out-of-fold net repair rate by initial action, user turns and latest user length",
              "measurement": "only the metadata and hash arms run fresh auxiliary predictions on scored rows",
              "arms": arms, "folds": folds, "paired_accuracy": pairs, "cpu_replay_seconds": perf_counter() - started}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
