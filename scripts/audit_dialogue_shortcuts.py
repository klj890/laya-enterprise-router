"""Training coverage, low-information controls and locked free-dialogue stress test."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch

from audit_research_comparisons import group_interval
from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import encode_rows, load_deployment_policy, load_questions, raw_logits, apply_policy
from enterprise_router.train import candidate_partitions
from free_dialogue_cases import cases
from short_evidence_panel import check_overlap
from sufficiency_panel import MISSING, parse, rows
from validate_evidence_sufficiency import timed, PREVIOUS
from validate_short_evidence_binding import (
    ROOT, MODEL, ARCHIVE, LABELS, digest, checkpoint_artifact_hashes, load_agent, datasets, panel_hash,
    add_features, fit_readout, embed, summarize,
)
from validate_text_baselines import fit_naive_bayes

FROZEN = "ff73eda80373e99aace8c445c1e0bedbc4f2c7cdefa67b42fc0077fb514ab0a9"
PLAN = ROOT / "docs/plans/2026-12-12-shortcut-audit.md"


def coverage(data):
    latest, prior = defaultdict(Counter), defaultdict(Counter)
    layouts = Counter()
    executions = defaultdict(Counter)
    for r in data:
        turns = r["state"]
        key = r["scenario_family_id"]
        latest[key, normalized_state(turns[-1:])][r["label"]] += 1
        if turns[:-1]:
            prior[key, normalized_state(turns[:-1])][r["label"]] += 1
        role_sequence = "/".join(t["role"] for t in turns)
        layouts[role_sequence] += 1
        executions[r["expected_execution"]][role_sequence] += 1
    return dict(n=len(data), families=len({r["scenario_family_id"] for r in data}),
                actions=Counter(r["label"] for r in data), execution_by_layout=executions, layouts=layouts,
                duplicates=len(data) - len({normalized_state(r["state"]) for r in data}),
                families_same_last_different_gold=len({k[0] for k, v in latest.items() if len(v) > 1}),
                families_same_history_different_gold=len({k[0] for k, v in prior.items() if len(v) > 1}),
                latest_only_oracle_correct=sum(max(c.values()) for c in latest.values()))


def view(row, which):
    last = row["state"][-1]["content"]
    if which == "prefix":
        value = last[:16]
    else:
        punct = "".join(char for char in last if unicodedata.category(char).startswith("P"))
        value = f"{len(row['state'])}|{punct}|{int('“' in last)}"
    return [{"role": "user", "content": value}]


def probe(train, evaluation, which):
    classifier = fit_naive_bayes([{"state": view(r, which), "label": r["label"]} for r in train])
    return {name: sum(classifier(view(r, which)) == r["label"] for r in dataset)
            for name, dataset in evaluation.items()}


def pair_metrics(data, predictions):
    rows_by_pair = defaultdict(list)
    by_topic = defaultdict(Counter)
    for r, action in zip(data, predictions, strict=True):
        rows_by_pair[r["scenario_family_id"]].append((r["label"], action))
        by_topic[r["domain"]]["total"] += 1
        by_topic[r["domain"]]["correct"] += r["label"] == action
    pairs = defaultdict(Counter)
    for (g1, p1), (g2, p2) in rows_by_pair.values():
        part = pairs["switch" if g1 != g2 else "stable"]
        part["total"] += 1
        part["both_correct"] += (g1, g2) == (p1, p2)
        part["changed"] += p1 != p2
    return dict(pairs=pairs, topic=by_topic, metrics=summarize(data, predictions),
                interval=group_interval([r["scenario_family_id"] for r in data],
                                        [int(r["label"] == p) for r, p in zip(data, predictions, strict=True)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("New output required")
    if digest(ROOT / "scripts/free_dialogue_cases.py") != FROZEN:
        raise ValueError("Diagnostic prompts have changed")
    previous = json.loads(PREVIOUS.read_text())
    artifacts = checkpoint_artifact_hashes(MODEL)
    if (artifacts != previous["checkpoint_sha256"] or digest(ARCHIVE) != previous["archive_sha256"]
            or any(digest(ROOT / "scripts" / f) != v for f, v in previous["code_sha256"].items())):
        raise ValueError("Changed historical inputs")
    times = {}
    torch.set_num_threads(2)
    agent = timed(times, "load", load_agent, MODEL, args.device)
    sets, inputs = datasets(agent, json.loads(ARCHIVE.read_text()))
    if inputs != previous["input_sha256"]:
        raise ValueError("Original data drift")
    old = candidate_partitions(ROOT / "data-v3")
    free, structured = list(cases()), rows()
    check_overlap(sets["mixed"] + sets["additional"], free)
    check_overlap(old["validation"] + sets["binding"] + structured, free)
    data = {"short_train": old["train"], "short_validation": old["validation"],
            "binding_train": sets["additional"], "binding_validation": sets["binding"],
            "structured": structured, "free": free}
    report = {"data": {k: coverage(v) for k, v in data.items()}, "probes": {}, "phrase": {}}
    for name in ("short", "binding"):
        scope = {"validation": data[name + "_validation"], "free": free}
        report["probes"][name] = {which: probe(data[name + "_train"], scope, which)
                                  for which in ("surface", "prefix")}
    for name, phrase in (("binding_train", "我选定的那项"), ("binding_validation", "我打算用的那一个")):
        report["phrase"][name] = {s: sum((s in r["state"][-1]["content"]) == (r["label"] == "clarify")
                                         for r in data[name]) for s in {phrase, "我选定的那项"}}
    count = Counter()
    for r in structured:
        target, query, records = parse(r["state"][0]["content"], r["state"][-1]["content"])
        if target and records[target][1] in MISSING:
            count[r["label"]] += 1
    report["target_placeholder"] = count
    policy = load_deployment_policy(MODEL / "policy.json")
    if policy["enabled"]:
        raise ValueError("Legacy policy drift")
    items = encode_rows(agent, load_questions(MODEL / "schema.json"), free,
                        agent.cfg["max_len"], agent.cfg["head_max_len"])
    if any(i["state_truncated"] for i in items):
        raise ValueError("Truncation in locked dialogue set")
    logits, forward = raw_logits(agent, items, batch_size=4)
    raw = [LABELS[i] for i in logits.argmax(1).tolist()]
    routed = [apply_policy(p, policy, action) for p, action in zip(logits.softmax(1).tolist(), raw, strict=True)]
    predictions = {"run3_raw": raw, "run3_default": routed}
    times.update(first_forward_four=forward[0], other_forward_batches_total=sum(forward[1:]))
    vectors = {k: timed(times, "embedding_" + k, embed, agent, v)
               for k, v in (("mixed", sets["mixed"]), ("additional", sets["additional"]),
                            ("old", sets["short"]), ("free", free),
                            ("last", [{"state": r["state"][-1:]} for r in free]))}
    trained = sets["mixed"] + sets["additional"]
    mix = fit_readout(vectors["mixed"], sets["mixed"])
    scoped = fit_readout(add_features(np.concatenate([vectors["mixed"], vectors["additional"]]), trained,
                                      "scoped"), trained)

    def labels(scores):
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")
        return [LABELS[i] for i in scores.argmax(axis=1)]

    for key, logits_old in (("mixed", mix(vectors["old"])),
                            ("scoped", scoped(add_features(vectors["old"], sets["short"], "scoped")))):
        if [(r["id"], p) for r, p in zip(sets["short"], labels(logits_old), strict=True)] != [
                (o["id"], o[key]) for o in previous["outcomes"]["short"]]:
            raise ValueError("Old predictions changed")
    predictions["mixed"] = labels(mix(vectors["free"]))
    predictions["last_only"] = labels(mix(vectors["last"]))
    predictions["scoped"] = labels(scoped(add_features(vectors["free"], free, "scoped")))
    parsed = 0
    for r in free:
        try:
            parse(r["state"][0]["content"], r["state"][-1]["content"])
        except ValueError:
            continue
        parsed += 1
    report.update(scope="synthetic free dialogues, development only", prompts_sha256=FROZEN,
                  plan_sha256=digest(PLAN), source_sha256=digest(Path(__file__)),
                  inputs=inputs, policy_sha256=digest(MODEL / "policy.json"),
                  previous_sha256=digest(PREVIOUS), model=artifacts, device=str(agent.device),
                  precision=str(next(agent.model.encoder.parameters()).dtype), ridge="cpu float64",
                  timing_seconds=times, old_decisions_verified_per_arm=len(sets["short"]),
                  rows_sha256={key: panel_hash(val) for key, val in data.items()},
                  structured_parsed=parsed, max_tokens=max(len(i["ids"]) for i in items),
                  metrics={name: pair_metrics(free, a) for name, a in predictions.items()},
                  predictions=[dict(id=r["id"], gold=r["label"], execution=r["expected_execution"],
                                    **{k: arm[i] for k, arm in predictions.items()}) for i, r in enumerate(free)])
    if checkpoint_artifact_hashes(MODEL) != artifacts:
        raise ValueError("Model drift")
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
