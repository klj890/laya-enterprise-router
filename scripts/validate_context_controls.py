"""Test how much context training can solve without ever reading the question."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from free_dialogue_cases import cases
from independent_long_development import audit_requests, build_requests, project_all
from short_evidence_panel import check_overlap, panel, validate_panel
from validate_cached_semantic_encoder import BATCH_SIZE, encoded, load_cached_model, task_and_evidence
from validate_context_transfer import (
    LOCKS, MODEL, PAIR_WEIGHT, PRIOR, RIDGE_PENALTY, ROOT, contrasts, development_sets,
    digest, examples, fit_readout, isolate, measure, panel_hash, predict,
)
from validate_evidence_sufficiency import SNAPSHOT, timed
from validate_independent_long_development import collect

TRANSFER = ROOT / "reports/evidence/context-transfer-2026-12-12.json"
PLAN = ROOT / "docs/plans/2026-12-12-context-controls.md"
SOURCES = {**LOCKS,
           "short_evidence_panel.py": "1b0b8d838acd3ff4433ef9c184a1fc6dcd0d45c8d694fe63eeec8773e150a9f3",
           "independent_long_development.py": "d1d1bb5e695ae50667d733c1ab5ceb97add33116e9cecc1d2571c5896252b4ae"}
ARMS = ("question", "history", "joint", "mixed_joint", "binding_joint")


def inputs(data, view):
    parts = [task_and_evidence(row) for row in data]
    if view == "joint":
        return parts
    if view not in ("history", "question"):
        raise ValueError(view)
    return [(q if view == "question" else h, None) for q, h in parts]


def binding_groups(data, predicted):
    groups = defaultdict(list)
    for r, a in zip(data, predicted, strict=True):
        groups[task_and_evidence(r)[1]].append((r["label"], a))
    if any(len(group) != 3 or len({g for g, _ in group}) != 3 for group in groups.values()):
        raise ValueError("Binding histories must have all three distinct targets")
    return dict(groups=len(groups), all_correct=sum(all(g == a for g, a in group) for group in groups.values()),
                changed=sum(len({a for _, a in group}) > 1 for group in groups.values()))


def prepare():
    if any(digest(ROOT / "scripts" / path) != sha for path, sha in SOURCES.items()):
        raise ValueError("Unexpected source change")
    transfer, prior = [json.loads(p.read_text()) for p in (TRANSFER, PRIOR)]
    tok = AutoTokenizer.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    train, val, meta = development_sets(tok, augment=False, include_components=True)
    requests = build_requests()
    audit_requests(requests)
    data = dict(short=val["short"], long=val["long"], free=list(cases()),
                binding=panel("validation"), independent=project_all(requests, tok))
    extra, base, binding = examples(), train["mixed"], panel("train")
    validate_panel(binding, "train")
    validate_panel(data["binding"], "validation")
    if (meta["inputs"] != transfer["inputs"] or panel_hash(extra) != transfer["rows_sha256"]["split"]
            or panel_hash(data["free"]) != transfer["rows_sha256"]["free"]
            or panel_hash(binding) != prior["rows_sha256"]["binding_train"]
            or panel_hash(data["binding"]) != prior["rows_sha256"]["binding_validation"]):
        raise ValueError("Development source drift")
    isolate(base + binding, extra, examples(True), data)
    check_overlap(binding, base)
    return dict(folds=extra, base=base, binding_train=binding, **data)


def run_arm(arm, data, vectors):
    extra = data["folds"]
    support = {"mixed_joint": ["base"], "binding_joint": ["base", "binding_train"]}.get(arm, [])
    rows = [row for key in support for row in data[key]]
    features = [vectors[key] for key in support]

    def fit(indices):
        subset = [extra[i] for i in indices]
        values = np.concatenate([*features, vectors["folds"][indices]])
        return fit_readout(values, rows + subset, pairs=contrasts(subset, len(rows)), pair_weight=PAIR_WEIGHT)

    out = [None] * len(extra)
    for fold in range(4):
        head = fit([i for i, row in enumerate(extra) if row["fold"] != fold])
        held = [i for i, row in enumerate(extra) if row["fold"] == fold]
        for i, label in zip(held, predict(head, vectors["folds"][held]), strict=True):
            out[i] = label
    head = fit(list(range(len(extra))))
    return dict(folds=out, **{k: predict(head, v) for k, v in vectors.items()
                             if k not in ("folds", "base", "binding_train")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected unused evidence path")
    times = {}
    torch.set_num_threads(2)
    data = prepare()
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    cache = {}

    def encode(keys):
        return encoded(model, tok, keys, cache, args.device, limit)

    timed(times, "first_batch", encode, inputs(data["base"][:BATCH_SIZE], "joint"))
    predictions = {}
    for view in ("question", "history", "joint"):
        start = perf_counter()
        vectors = {k: encode(inputs(rows, view)) for k, rows in data.items()
                   if view == "joint" or k not in ("base", "binding_train")}
        times["warm_cached_" + view] = perf_counter() - start
        for arm in (ARMS[2:] if view == "joint" else (view,)):
            predictions[arm] = timed(times, "fit_predict_" + arm, run_arm, arm, data, vectors)
        print("Encoded", view, len(cache), flush=True)
    results = {}
    for arm, panels in predictions.items():
        results[arm] = {}
        for name, actions in panels.items():
            score = measure(data[name], actions, predictions["history"][name], name)
            score["vs_history"] = score.pop("vs_base")
            if name == "binding":
                score["matched_histories"] = binding_groups(data[name], actions)
            if name == "independent":
                study = collect(data[name], actions)
                for key in ("anchors", "focus", "request_completion"):
                    score[key] = study[key]
            results[arm][name] = score
        print(arm, {k: v["correct"] for k, v in results[arm].items()})
    result = dict(scope="Known synthetic panels and family crossfit only", sources=SOURCES,
                  plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), transfer_sha256=digest(TRANSFER),
                  transfer_code_sha256=digest(ROOT / "scripts/validate_context_transfer.py"),
                  model_sha256=sha, device=str(next(model.parameters()).device),
                  precision=str(next(model.parameters()).dtype), readout="CPU float64",
                  timing_seconds=times, unique_inputs=len(cache), batch_size=BATCH_SIZE,
                  weight=PAIR_WEIGHT, ridge=RIDGE_PENALTY, rows_sha256={k: panel_hash(v) for k, v in data.items()},
                  results=results)
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
