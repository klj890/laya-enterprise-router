"""Frozen context transfer using two archived train-only sources, without answer cues."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_dialogue_shortcuts import FROZEN, pair_metrics
from audit_research_comparisons import paired
from context_pair_training import FAMILIES
from context_relation_training import TRAIN_FAMILIES
from enterprise_router.candidate_data import normalized_state
from enterprise_router.runtime import LABELS, checkpoint_artifact_hashes, load_agent
from free_dialogue_cases import cases
from short_evidence_panel import check_overlap, panel
from sufficiency_panel import rows as structured_rows
from validate_context_pair_training import PAIR_WEIGHT
from validate_evidence_sufficiency import timed
from validate_frozen_encoder import BATCH_SIZE, RIDGE_PENALTY, embed, fit_readout
from validate_lexical_routing import development_sets, score_predictions
from validate_short_evidence_binding import ARCHIVE, MODEL, ROOT, digest, panel_hash

PLAN = ROOT / "docs/plans/2026-12-12-context-transfer.md"
PRIOR = ROOT / "reports/evidence/dialogue-shortcuts-2026-12-12.json"
LOCKS = {
    "context_pair_training.py": "6677ab97e26022dff73efd50209293c4a6728f727c77cbd6a9475f744e7a0832",
    "context_relation_training.py": "bf6daf08efbe81d7e177491671b4c726093ea44b027a5100ead9b056e7512d6d",
    "free_dialogue_cases.py": FROZEN,
}
ARMS = ("base", "joined", "split", "contrast")


def examples(joined=False):
    def groups():
        for i, (family, focus, *variants) in enumerate(FAMILIES):
            yield "pair", i, "context-train-" + family, focus, [
                (context, action, kind) for context, _cue, action, kind in variants]
        for i, (family, _domain, focus, *contexts) in enumerate(TRAIN_FAMILIES):
            yield "triplet", i, family, focus, [
                (context, action, "direct" if action == "skip" else action)
                for action, context in zip(LABELS, contexts, strict=True)]

    output = []
    for source, i, family, focus, variants in groups():
        for j, (context, action, kind) in enumerate(variants):
            key = f"{family}-context-{j}"
            messages = [context + "\n" + focus] if joined else [context, focus]
            output.append(dict(id=key, scenario_family_id=family, group_id=family, request_id=key,
                               conversation_id=key, split="train", fold=i % 4, source=source,
                               state=[dict(role="user", content=s) for s in messages],
                               label=action, expected_execution=kind))
    return output


def contrasts(rows, offset):
    by_family = defaultdict(list)
    for idx, row in enumerate(rows):
        by_family[row["scenario_family_id"]].append(idx)
    return [(i + offset, j + offset) for group in by_family.values() for i, j in combinations(group, 2)
            if rows[i]["label"] != rows[j]["label"]]


def isolate(base, extra, joined, evaluation):
    held = [r for data in evaluation.values() for r in data]
    for variant in (extra, joined):
        check_overlap(base + variant, held)
        check_overlap(variant, base)
    def last(rows):
        return {normalized_state(r["state"][-1:]) for r in rows}
    if last(extra) & last(held + base):
        raise ValueError("A training focus repeats an evaluation or base question")
    for fold in range(4):
        seen, unseen = ([r for r in extra if (r["fold"] == fold) == flag] for flag in (False, True))
        check_overlap(seen, unseen)
        if last(seen) & last(unseen):
            raise ValueError("Repeated focus across folds")


def predict(head, features):
    scores = head(features)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    return [LABELS[i] for i in scores.argmax(axis=1)]


def train(base, extra, vectors, indices):
    rows = [extra[i] for i in indices]
    pairs = contrasts(rows, len(base))
    joined = np.concatenate((vectors["base"], vectors["joined"][indices]))
    split = np.concatenate((vectors["base"], vectors["split"][indices]))
    return {"joined": fit_readout(joined, base + rows),
            "split": fit_readout(split, base + rows),
            "contrast": fit_readout(split, base + rows, pairs=pairs, pair_weight=PAIR_WEIGHT)}


def crossfit(base, extra, vectors, baseline):
    predictions = {arm: [None] * len(extra) for arm in ARMS}
    for fold in range(4):
        seen = [i for i, r in enumerate(extra) if r["fold"] != fold]
        held = [i for i, r in enumerate(extra) if r["fold"] == fold]
        heads = dict(base=baseline, **train(base, extra, vectors, seen))
        for arm, head in heads.items():
            for i, action in zip(held, predict(head, vectors["split"][held]), strict=True):
                predictions[arm][i] = action
    return predictions


def measure(data, actions, reference, name):
    score = score_predictions(data, actions, group_by_request=name == "long")
    gold = [r["label"] for r in data]
    hits = [g == a for g, a in zip(gold, actions, strict=True)]
    score.update(correct=sum(hits), total=len(data), predicted=Counter(actions),
                 false_clarify=sum(a == "clarify" and not hit for a, hit in zip(actions, hits, strict=True)))
    families = [r["scenario_family_id"] for r in data]
    score["vs_base"] = paired(families, [g == a for g, a in zip(gold, reference, strict=True)], hits)
    if name == "free":
        score["pairs"] = pair_metrics(data, actions)["pairs"]
    if name == "folds":
        sources = defaultdict(lambda: defaultdict(list))
        for row, hit, pred in zip(data, hits, score["predictions"], strict=True):
            sources[row["source"]][row["scenario_family_id"]].append(hit)
            pred.update(fold=row["fold"], family=row["scenario_family_id"], source=row["source"])
        score["sources"] = {key: dict(families=len(groups), complete=sum(map(all, groups.values())),
                                     correct=sum(map(sum, groups.values())), total=sum(map(len, groups.values())))
                            for key, groups in sources.items()}
    return score


def verify_baseline(results, archive, prior):
    for key in ("short", "long"):
        if results[key]["predictions"] != archive["results"]["mixed"][key]["predictions"]:
            raise ValueError(f"Historical {key} decisions drifted")
    if [(r["id"], r["gold_action"], r["final_action"]) for r in results["free"]["predictions"]] != [
            (r["id"], r["gold"], r["mixed"]) for r in prior["predictions"]]:
        raise ValueError("Historical dialogue predictions drifted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    if any(digest(ROOT / "scripts" / file) != sha for file, sha in LOCKS.items()):
        raise ValueError("Source material drift")
    archive, prior = [json.loads(p.read_text()) for p in (ARCHIVE, PRIOR)]
    model = checkpoint_artifact_hashes(MODEL)
    if model != prior["model"] or model["model.safetensors"] != archive["checkpoint_sha256"]:
        raise ValueError("Model drift")
    times = {}
    torch.set_num_threads(2)
    agent = timed(times, "load", load_agent, MODEL, args.device)
    training, evaluation, meta = development_sets(agent.tok, augment=False)
    base, extra, joined = training["mixed"], examples(), examples(joined=True)
    free = list(cases())
    if meta["inputs"] != archive["inputs"] or panel_hash(free) != prior["rows_sha256"]["free"]:
        raise ValueError("Data drift")
    data = dict(short=evaluation["short"], long=evaluation["long"], free=free)
    isolate(base, extra, joined, dict(**data, binding=panel("validation"), structured=structured_rows()))
    print("Input and split checks passed", flush=True)
    first = timed(times, "first_batch", embed, agent, base[:BATCH_SIZE])
    rest = timed(times, "warm_base_remainder", embed, agent, base[BATCH_SIZE:])
    vectors = {"base": np.concatenate((first, rest))}
    for name, rows in dict(joined=joined, split=extra, **data).items():
        vectors[name] = timed(times, "warm_" + name, embed, agent, rows)
    start = perf_counter()
    baseline = fit_readout(vectors["base"], base)
    folds = crossfit(base, extra, vectors, baseline)
    heads = dict(base=baseline, **train(base, extra, vectors, list(range(len(extra)))))
    times["fit_and_crossfit"] = perf_counter() - start
    predictions = {arm: dict(folds=folds[arm], **{key: predict(head, vectors[key]) for key in data})
                   for arm, head in heads.items()}
    results = {arm: {name: measure(rows, predictions[arm][name], predictions["base"][name], name)
                     for name, rows in dict(folds=extra, **data).items()} for arm in ARMS}
    verify_baseline(results["base"], archive, prior)
    report = dict(scope="Synthetic train-only crossfit and known development panels. No checkpoint selection.",
                  plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), model=model,
                  sources=LOCKS, inputs=meta["inputs"], prior_sha256=digest(PRIOR), archive_sha256=digest(ARCHIVE),
                  rows_sha256={k: panel_hash(v) for k, v in dict(base=base, split=extra, joined=joined, **data).items()},
                  base=len(base), extra=len(extra), executions=Counter(r["expected_execution"] for r in extra),
                  pairs=len(contrasts(extra, 0)), weight=PAIR_WEIGHT, ridge=RIDGE_PENALTY,
                  device=str(agent.device), precision=str(next(agent.model.encoder.parameters()).dtype),
                  readout="CPU float64", timing_seconds=times, batch_size=BATCH_SIZE,
                  baseline_decisions_verified=sum(map(len, data.values())), results=results)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")
    for arm, panels in results.items():
        print(arm, {k: v["correct"] for k, v in panels.items()}, panels["free"]["pairs"])


if __name__ == "__main__":
    main()
