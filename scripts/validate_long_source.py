"""Local train-source and long-input ablations, without modifying any data or deployed model."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch

from audit_research_comparisons import paired
from long_training_coverage import development_rows
from short_evidence_panel import check_overlap
from validate_context_controls import (
    ROOT, PAIR_WEIGHT, RIDGE_PENALTY, BATCH_SIZE, SNAPSHOT, binding_groups, collect, contrasts,
    digest, encoded, fit_readout, load_cached_model, measure, panel_hash, predict, prepare, timed,
    task_and_evidence,
)

PLAN = ROOT / "docs/plans/2026-12-12-long-source.md"
PREVIOUS = ROOT / "reports/evidence/note-control-2026-12-12.json"
LOCK = "c4c3f083c1e577273996ec152f594ed4a3047b5700d444d9d45d832ac27a6fa4"
PANELS = ("short", "long", "binding", "free", "independent")
TRAIN = ("short_train", "long_train", "binding_train", "folds")
IDS = re.compile(r"tenant-\d+|[LF]\d+-\d+")
POSITION = re.compile(r"^(?:沿用背景材料指定的同一租户，|仅在上一项成功完成后，)+")
ARMS = {
    "A": ("raw", "raw", TRAIN), "B": ("raw", "clean", TRAIN),
    "C": ("raw", "task", TRAIN), "D": ("raw", "shared", TRAIN),
    "E": ("clean", "clean", TRAIN),
    "F": ("clean", "clean", ("short_train", "binding_train", "folds")),
    "G": ("clean", "clean", ("long_train", "binding_train", "folds")),
    "H": ("clean", "clean", (*TRAIN, "coverage")),
}


def view(row, mode):
    task, shared = task_and_evidence(row)
    if mode not in ("raw", "clean", "task", "shared"):
        raise ValueError(mode)
    if mode == "raw" or "projection_components" not in row:
        return task, shared
    task = POSITION.sub("", IDS.sub("", task))
    shared = IDS.sub("", shared)
    return ("" if mode == "shared" else task, "" if mode == "task" else shared)


def fold_assignment(rows):
    owners = {}
    mapping = {}
    result = []
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Unexpected training source")
        i = mapping.setdefault(row["request_id"], len(mapping) % 4)
        for field in ("scenario_family_id", "group_id", "conversation_id"):
            if owners.setdefault((field, row[field]), i) != i:
                raise ValueError(f"Split family in {field}")
        result.append(i)
    return result


def audit_templates(split):
    path = ROOT / f"data-v3-long/{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if any(r["split"] != split for r in rows):
        raise ValueError("Unexpected partition")
    counts = defaultdict(Counter)
    for row in rows:
        for t in row["subtasks"]:
            counts[t["task_template_family"]][t["gold_action"]] += 1
    return dict(sha256=digest(path), requests=len(rows), templates=counts)


def read_data():
    if digest(PREVIOUS) != LOCK:
        raise ValueError("Previous evidence changed")
    prior = json.loads(PREVIOUS.read_text())
    data = prepare()
    if {k: panel_hash(v) for k, v in data.items()} != prior["rows_sha256"]:
        raise ValueError("Panel drift")
    base = data.pop("base")
    data["long_train"] = [r for r in base if "projection_components" in r]
    data["short_train"] = [r for r in base if "projection_components" not in r]
    if base != data["short_train"] + data["long_train"]:
        raise ValueError("Source order drift")
    data["coverage"] = list(development_rows())
    train = [r for k in TRAIN for r in data[k]]
    validation = [r for k in PANELS for r in data[k]]
    check_overlap(train + data["coverage"], validation)
    check_overlap(data["coverage"], train)
    if any(r["split"] != "train" for r in train + data["coverage"]):
        raise ValueError("Non-training input")
    return data, prior


def support(data):
    report = {}
    assignments = fold_assignment(data["long_train"])
    for mode in ("raw", "clean", "task", "shared"):
        keys = {k: [view(r, mode) for r in rows] for k, rows in data.items()}
        seen = {x for k in (*TRAIN, "coverage") for x in keys[k]}
        folded = defaultdict(set)
        for key, f in zip(keys["long_train"], assignments, strict=True):
            folded[key].add(f)
        report[mode] = dict(unique={k: len(set(v)) for k, v in keys.items()},
                            cross_partition_rows={k: sum(x in seen for x in keys[k]) for k in PANELS},
                            long_oof_repeated_inputs=sum(len(folded[x]) > 1 for x in keys["long_train"]),
                            paired_input_hashes={k: panel_hash(v) for k, v in keys.items()})
    return report


def train_model(data, features, mode, sources, held=None):
    blocks, rows, pairs = [], [], []
    for k in sources:
        part = data[k]
        vectors = features[mode, k]
        if k == "long_train" and held is not None:
            keep = [i for i, f in enumerate(fold_assignment(part)) if f != held]
            part, vectors = [part[i] for i in keep], vectors[keep]
        if k == "folds":
            pairs = contrasts(part, len(rows))
        if any(r["split"] != "train" for r in part):
            raise ValueError("Only train inputs may be fitted")
        blocks.append(vectors)
        rows.extend(part)
    if len(pairs) != 90:
        raise ValueError("Paired supervision drift")
    return fit_readout(np.concatenate(blocks), rows, pairs=pairs, pair_weight=PAIR_WEIGHT)


def infer(data, features):
    heads = {}
    predictions = {}
    for arm, (mode, test_view, sources) in ARMS.items():
        if (mode, sources) not in heads:
            heads[mode, sources] = train_model(data, features, mode, sources)
        head = heads[mode, sources]
        predictions[arm] = {k: predict(head, features[test_view, k]) for k in PANELS}
    folds = fold_assignment(data["long_train"])
    for arm in ("A", "E"):
        mode, _, sources = ARMS[arm]
        actions = [None] * len(folds)
        for fold in range(4):
            indices = [i for i, f in enumerate(folds) if f == fold]
            head = train_model(data, features, mode, sources, held=fold)
            for i, action in zip(indices, predict(head, features[mode, "long_train"][indices]), strict=True):
                actions[i] = action
        predictions[arm]["long_train"] = actions
    return predictions


def request_scores(rows, actions):
    by_request = defaultdict(list)
    for row, action in zip(rows, actions, strict=True):
        by_request[row["request_id"]].append(row["label"] == action)
    return {k: all(v) for k, v in by_request.items()}


def score_all(data, predictions, prior):
    results, checked = {}, 0
    for arm, panels in predictions.items():
        results[arm] = {}
        for k, actions in panels.items():
            rows = data[k]
            score = measure(rows, actions, predictions["A"][k], "long" if k == "long_train" else k)
            if arm == "A" and k in PANELS:
                if score["predictions"] != prior["results"]["baseline"][k]["predictions"]:
                    raise ValueError(f"Prediction drift on {k}")
                checked += len(rows)
            gold = [r["label"] for r in rows]
            score["vs_E"] = paired([r["scenario_family_id"] for r in rows],
                                   [g == a for g, a in zip(gold, predictions["E"][k], strict=True)],
                                   [g == a for g, a in zip(gold, actions, strict=True)])
            score["wrong_skip"] = Counter(g for g, a in zip(gold, actions, strict=True) if a == "skip" and g != a)
            if k == "independent":
                diagnostics = collect(rows, actions)
                for field in ("anchors", "focus", "request_completion"):
                    score[field] = diagnostics[field]
            if k == "binding":
                score["matched_histories"] = binding_groups(rows, actions)
            if "request_completion" in score:
                current = request_scores(rows, actions)
                score["whole"] = dict(correct=sum(current.values()), total=len(current))
                for ref in ("A", "E"):
                    before = request_scores(rows, predictions[ref][k])
                    score["whole"]["vs_" + ref] = dict(
                        gained=[i for i in current if current[i] and not before[i]],
                        lost=[i for i in current if before[i] and not current[i]])
            results[arm][k] = score
    return results, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new path")
    times = {}
    torch.set_num_threads(2)
    data, prior = timed(times, "prepare", read_data)
    spans = support(data)
    model, tokenizer, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    if sha != prior["model_sha256"]:
        raise ValueError("Weight drift")
    cache, features = {}, {}

    def encode(rows, mode):
        return encoded(model, tokenizer, [view(r, mode) for r in rows], cache, args.device, limit)

    timed(times, "first_batch", encode, data["short_train"][:BATCH_SIZE], "raw")
    for mode in ("raw", "clean", "task", "shared"):
        for k, rows in data.items():
            if mode in ("task", "shared") and k not in PANELS:
                continue
            features[mode, k] = timed(times, "warm_" + mode + "_" + k, encode, rows, mode)
    predictions = timed(times, "fit_predict", infer, data, features)
    results, checked = timed(times, "score", score_all, data, predictions, prior)
    report = dict(scope="Synthetic train and development only. No tuning or deployment.",
                  plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), reference_sha256=LOCK,
                  verified_decisions=checked, rows_sha256={k: panel_hash(v) for k, v in data.items()},
                  row_counts={k: len(v) for k, v in data.items()}, arms=ARMS, support=spans,
                  templates={s: audit_templates(s) for s in ("train", "validation")},
                  model_sha256=sha, batch_size=BATCH_SIZE, unique_inputs=len(cache), timing_seconds=times,
                  device=str(next(model.parameters()).device), precision=str(next(model.parameters()).dtype),
                  readout="CPU float64", ridge=RIDGE_PENALTY, pair_weight=PAIR_WEIGHT, results=results)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")
    for arm, scores in results.items():
        print(arm, scores["long"]["correct"], scores["long"]["whole"]["correct"], scores["long"]["wrong_skip"])


if __name__ == "__main__":
    main()
