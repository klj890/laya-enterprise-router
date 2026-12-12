"""Whole-template crossfit and task-only readouts using fixed, pre-existing training sources."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch
from transformers import AutoTokenizer

from enterprise_router.runtime import LABELS
from project_long_training import project
from run_research_record import execute
from validate_context_controls import MODEL, task_and_evidence
from validate_long_direct_panel import panel
from validate_long_source import (
    BATCH_SIZE, PANELS, RIDGE_PENALTY, ROOT, SNAPSHOT, binding_groups, check_overlap, collect, digest,
    encoded, fit_readout, load_cached_model, panel_hash, predict, read_data, request_scores, timed, view,
)
from validate_lexical_routing import score_predictions
from audit_dialogue_shortcuts import pair_metrics

PLAN = ROOT / "docs/plans/2026-12-12-template-transfer.md"
PRIOR = ROOT / "reports/evidence/long-source-2026-12-12/results.json"
LOCK = "fd79e4f7fdc7bdd1b201dc12f61d00d6b5cf35c50cb5e7375ba8dbbfccfc07a3"
EXECUTIONS = ("retrieve", "direct", "live_tool", "clarify")
METHODS = ("ridge", "template_ridge", "execution_cosine", "template_cosine")
EVAL = (*PANELS, "direct")


def query(row):
    task = view(row, "task")[0]
    return re.sub(r"^背景材料指定共享租户为[^。\n]+。\n", "", task)


def prepare():
    if digest(PRIOR) != LOCK:
        raise ValueError("Source experiment changed")
    prior = json.loads(PRIOR.read_text())
    data, _ = read_data()
    if {k: panel_hash(v) for k, v in data.items()} != prior["rows_sha256"]:
        raise ValueError("Unexpected training or evaluation change")
    templates = {}
    for line in (ROOT / "data-v3-long/train.jsonl").read_text().splitlines():
        row = json.loads(line)
        for part in row["subtasks"]:
            templates[row["id"] + ":" + part["subtask_id"]] = part["task_template_family"]
    tok = AutoTokenizer.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    data["direct"] = []
    for row in panel(tok):
        raw = dict(row, request_id=row["id"], group_id=row["id"], conversation_id=row["id"],
                   domain="supplemental", split="validation")
        data["direct"].extend(project(raw, "validation", tok, include_components=True))
    check_overlap(data["coverage"] + data["long_train"], [r for k in EVAL for r in data[k]])
    for row in data["coverage"]:
        templates[row["id"]] = row["scenario_family_id"]
    return {k: data[k] for k in ("coverage", "long_train", *EVAL)}, templates


def fold_index(rows):
    folds = []
    families = defaultdict(set)
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Cannot use validation for fitting")
        slot = int(row["scenario_family_id"].rsplit("-", 1)[1]) - 1
        families[slot].add(row["scenario_family_id"])
        folds.append(slot)
    if set(families) != set(range(6)) or any(len(ids) != 4 for ids in families.values()):
        raise ValueError("Expected four complete template families per fold")
    for slot in range(6):
        seen, held = ([r for r, n in zip(rows, folds, strict=True) if (n == slot) == flag] for flag in (False, True))
        check_overlap(seen, held)
        if Counter(r["expected_execution"] for r in held) != Counter({k: 8 for k in EXECUTIONS}):
            raise ValueError("Incomplete execution support")
        if {query(r) for r in seen} & {query(r) for r in held}:
            raise ValueError("Repeated task after removing the tenant prompt")
    return folds


def group_centers(values, rows, templates):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["split"] != "train":
            raise ValueError("Training only")
        groups[templates[row["id"]]].append(i)
    centers, representatives = [], []
    for key, indices in sorted(groups.items()):
        labels = {(rows[i]["label"], rows[i]["expected_execution"]) for i in indices}
        if len(labels) != 1:
            raise ValueError("A template has conflicting execution targets")
        label, kind = labels.pop()
        if label != ("skip" if kind in ("direct", "live_tool") else kind):
            raise ValueError("Execution and action are inconsistent")
        centers.append(values[indices].mean(axis=0, dtype=np.float64))
        representatives.append(dict(request_id=key, label=label, expected_execution=kind))
    return np.stack(centers), representatives


def cosine_head(vectors, actions):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms == 0) or set(actions) != set(LABELS):
        raise ValueError("Incomplete or invalid prototypes")
    unit = vectors / norms
    def classify(values):
        # Text2Vec query embeddings already have unit length.
        scores = values @ unit.T
        return np.stack([scores[:, [i for i, a in enumerate(actions) if a == label]].max(axis=1)
                         for label in LABELS], axis=1)
    return classify


def heads(values, rows, templates):
    centers, representatives = group_centers(values, rows, templates)
    execution = np.stack([centers[[i for i, r in enumerate(representatives)
                                   if r["expected_execution"] == k]].mean(axis=0) for k in EXECUTIONS])
    return dict(ridge=fit_readout(values, rows), template_ridge=fit_readout(centers, representatives),
                execution_cosine=cosine_head(execution, ["retrieve", "skip", "skip", "clarify"]),
                template_cosine=cosine_head(centers, [r["label"] for r in representatives]))


def infer(data, vectors, templates, folds):
    coverage = data["coverage"]
    output = {}
    for scope in ("coverage", "combined"):
        extra = data["long_train"] if scope == "combined" else []
        for method in METHODS:
            output[scope + "_" + method] = {"coverage": [None] * len(coverage)}
        for slot in (*range(6), None):
            seen = [i for i, f in enumerate(folds) if f != slot]
            held = [i for i, f in enumerate(folds) if f == slot]
            train = [coverage[i] for i in seen] + extra
            matrix = vectors["coverage"][seen]
            if extra:
                matrix = np.concatenate((matrix, vectors["long_train"]))
            for method, head in heads(matrix, train, templates).items():
                result = output[scope + "_" + method]
                if slot is None:
                    result.update({k: predict(head, vectors[k]) for k in EVAL})
                else:
                    actions = predict(head, vectors["coverage"][held])
                    for i, a in zip(held, actions, strict=True):
                        result["coverage"][i] = a
    return output


def evaluate(data, predictions):
    results = {}
    for arm, panels in predictions.items():
        results[arm] = {}
        for name, actions in panels.items():
            if None in actions:
                raise ValueError("Missing predictions")
            rows = data[name]
            grouped = name in ("long", "independent", "direct")
            score = score_predictions(rows, actions, group_by_request=grouped)
            score.update(correct=sum(r["label"] == a for r, a in zip(rows, actions, strict=True)),
                         total=len(rows), predicted=Counter(actions))
            if grouped:
                outcomes = request_scores(rows, actions)
                score["whole"] = dict(correct=sum(outcomes.values()), total=len(outcomes))
            if name == "coverage":
                per_family = Counter()
                for row, a in zip(rows, actions, strict=True):
                    per_family[row["scenario_family_id"]] += a == row["label"]
                score["family_hits"] = per_family
                score["complete_families"] = sum(n == 8 for n in per_family.values())
            if name == "independent":
                counts = collect(rows, actions)
                score.update(focus=counts["focus"], anchors=counts["anchors"])
                if score["focus"]["correct"] != 24 or score["focus"]["all_three_correct"]:
                    raise ValueError("Task-only control responded to a hidden context")
            if name == "binding":
                score["matched_histories"] = binding_groups(rows, actions)
            if name == "free":
                score["pairs"] = pair_metrics(rows, actions)["pairs"]
                if score["pairs"]["switch"]["changed"]:
                    raise ValueError("Same final query changed predictions")
            results[arm][name] = score
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output-dir", type=Path)
    group.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), "template-transfer", Path(__file__).resolve(), args.device)
    if args.output.exists():
        parser.error("Use a new output path")
    times = {}
    torch.set_num_threads(2)
    data, templates = timed(times, "prepare", prepare)
    folds = fold_index(data["coverage"])
    training = {query(r) for k in ("coverage", "long_train") for r in data[k]}
    overlap = {k: sum(query(r) in training for r in data[k]) for k in EVAL}
    if any(overlap.values()) or {query(r) for r in data["long_train"]} & {query(r) for r in data["coverage"]}:
        raise ValueError(f"Training query overlap {overlap}")
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    cache = {}
    def encode(rows):
        return encoded(model, tok, [(query(r), None) for r in rows], cache, args.device, limit)
    timed(times, "first_batch", encode, data["coverage"][:BATCH_SIZE])
    vectors = {k: timed(times, "warm_" + k, encode, rows) for k, rows in data.items()}
    predictions = timed(times, "fit_predict", infer, data, vectors, templates, folds)
    results = timed(times, "score", evaluate, data, predictions)
    report = dict(scope="Task-only diagnostic on synthetic training and development material",
                  plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), prior_sha256=LOCK,
                  model_sha256=sha, device=str(next(model.parameters()).device), precision=str(next(model.parameters()).dtype),
                  readout="CPU float64", ridge=RIDGE_PENALTY, batch_size=BATCH_SIZE, unique_inputs=len(cache),
                  rows_sha256={k: panel_hash(rows) for k, rows in data.items()}, template_sizes=Counter(templates.values()),
                  query_sha256={k: panel_hash([query(r) for r in rows]) for k, rows in data.items()},
                  cross_partition_query_overlap=overlap, timing_seconds=times,
                  fold_by_family={r["scenario_family_id"]: f for r, f in zip(data["coverage"], folds, strict=True)},
                  results=results)
    with args.output.open("x") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    for arm, panels in results.items():
        print(arm, panels["coverage"]["correct"], panels["coverage"]["complete_families"],
              panels["long"]["whole"]["correct"], panels["independent"]["whole"]["correct"])


if __name__ == "__main__":
    main()
