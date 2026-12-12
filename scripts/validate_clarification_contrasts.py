"""R13. Compare existing train-only contrasts and action-specific clarification boundaries."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from audit_long_studies import deltas
from replay_context_studies import EVIDENCE, ROOT, digest, write
from run_research_record import execute
from validate_missing_arguments import (
    BATCH_SIZE, EVAL, KEYS, RIDGE_PENALTY, SNAPSHOT, encoded, evaluate, fold_index,
    load, load_cached_model, panel_hash, query, scope, timed,
)

STUDY = "clarification-contrasts"
PLAN = ROOT / "docs/plans/2026-12-12-clarification-contrasts.md"
PRIOR = EVIDENCE / "missing-arguments-2026-12-12/results.json"
LOCK = "f57464f3e1c1606e4723c27f376d035fd6520e00b400ee9abaef6ebc86ee63ba"
LOSSES = {"plain": (0, 0), "pair": (1, 0), "variance": (0, 1), "combined": (1, 1)}
HEADS = ("pooled", "retrieve", "skip")
MODES = ("pooled", "routed", "both")
SOURCES = ("coverage", "long_train", "data-v3")


def annotate(data):
    long_ids = {r["id"] + ":" + t["subtask_id"]: t["task_template_family"]
                for r in map(json.loads, (ROOT / "data-v3-long/train.jsonl").read_text().splitlines())
                for t in r["subtasks"]}
    meta, inventory = {}, {}
    for source in SOURCES:
        meta[source] = []
        for row in data[source]:
            if row["split"] != "train":
                raise ValueError("Only training sources may supply contrasts")
            template = (long_ids[row["id"]] if source == "long_train" else
                        row["scenario_family_id"] if source == "coverage" else row["template_family"])
            key = f"{source}/{template}"
            group = inventory.setdefault(key, dict(label=row["label"], count=0, first_id=row["id"],
                                                    example=query(row)))
            if group["label"] != row["label"]:
                raise ValueError("Template labels disagree")
            group["count"] += 1
            meta[source].append(dict(template=key, label=row["label"], split=row["split"],
                                     triple=row["scenario_family_id"] if source == "data-v3" else None))
    return meta, inventory


def training_pairs(rows):
    families = defaultdict(dict)
    for i, r in enumerate(rows):
        if r["split"] != "train":
            raise ValueError("Non-training row")
        family = r["triple"]
        if family is not None:
            if r["label"] in families[family]:
                raise ValueError("Duplicate action in a short family")
            families[family][r["label"]] = i
    if not families or any(set(g) != {"clarify", "retrieve", "skip"} for g in families.values()):
        raise ValueError("Incomplete family")
    return [(g["clarify"], g[k]) for g in families.values() for k in ("retrieve", "skip")]


def fit(x, rows, head):
    if head not in HEADS or len(rows) != len(x):
        raise ValueError("Invalid head or feature count")
    pairs = training_pairs(rows)
    idx = [i for i, r in enumerate(rows) if head == "pooled" or r["label"] in ("clarify", head)]
    groups = defaultdict(list)
    for j, i in enumerate(idx):
        groups[rows[i]["template"]].append(j)
    targets = np.array([1. if rows[i]["label"] == "clarify" else -1. for i in idx])
    weights = np.where(targets > 0, .5 / (targets > 0).sum(), .5 / (targets < 0).sum())
    values = x[idx].astype(np.float64)
    mean = weights @ values
    z = values - mean
    wzt = z.T * weights
    gram = wzt @ z + RIDGE_PENALTY * np.eye(z.shape[1])
    rhs = wzt @ targets
    residuals = np.empty_like(z)
    for group in groups.values():
        if len(set(targets[group])) != 1:
            raise ValueError("Mixed template")
        residuals[group] = z[group] - z[group].mean(axis=0)
    var = (residuals.T * weights) @ residuals
    left, right = np.array([(i, j) for i, j in pairs if head == "pooled" or rows[j]["label"] == head]).T
    dx = x[left].astype(np.float64) - x[right]
    pair_gram = dx.T @ dx * (.05 / len(left))
    pair_rhs = dx.sum(axis=0) * (.1 / len(left))
    solutions = {key: np.linalg.solve(gram + a*pair_gram + b*var, rhs + a*pair_rhs)
                 for key, (a, b) in LOSSES.items()}
    return mean, solutions, dict(positive=int((targets > 0).sum()), negative=int((targets < 0).sum()),
                                 pairs=len(left), templates=len(groups))


def decide(mode, action, scores):
    if action not in ("clarify", "retrieve", "skip") or mode not in MODES:
        raise ValueError("Unknown prior action or mode")
    if mode == "both":
        return min(scores["retrieve"], scores["skip"])
    if mode == "routed" and action != "clarify":
        return scores[action]
    return scores["pooled"]


def crossfit(vectors, meta, folds):
    margins = {key: {k: {h: [None]*len(vectors[k]) for h in HEADS} for k in KEYS} for key in LOSSES}
    support = {}
    for fold in (*range(6), None):
        seen = [i for i, f in enumerate(folds) if f != fold]
        rows = [meta["coverage"][i] for i in seen] + meta["long_train"] + meta["data-v3"]
        inputs = np.concatenate([vectors["coverage"][seen], vectors["long_train"], vectors["data-v3"]])
        panels = ({k: list(range(len(vectors[k]))) for k in EVAL} if fold is None else
                  {"coverage": [i for i, f in enumerate(folds) if f == fold]})
        support[str(fold)] = {}
        for h in HEADS:
            mean, coef, support[str(fold)][h] = fit(inputs, rows, h)
            for k, idx in panels.items():
                for loss, v in coef.items():
                    vals = (vectors[k][idx] - mean) @ v
                    if not np.isfinite(vals).all():
                        raise ValueError("Invalid decision margin")
                    for i, s in zip(idx, vals.tolist(), strict=True):
                        margins[loss][k][h][i] = s
    return margins, support


def evaluate_all(data, base, archived, heads):
    scores, max_error = {}, 0.
    for loss, panels in heads.items():
        for mode in MODES:
            by_panel = {}
            for k, panel in panels.items():
                old = base[k]
                values = [decide(mode, r["final_action"], {h: panel[h][i] for h in HEADS})
                          for i, r in enumerate(old["predictions"])]
                result = evaluate(data[k], old, values, k)
                if (loss, mode) == ("plain", "pooled"):
                    error = max(abs(a-b) for a, b in zip(values, archived[k]["margins"], strict=True))
                    max_error = max(error, max_error)
                    if max_error > 1e-6 or result["predictions"] != archived[k]["predictions"]:
                        raise ValueError(f"C replication failed on {k}, maximum error {max_error}")
                result["vs_C"] = {f: len(v) for f, v in deltas(archived[k], result).items()}
                by_panel[k] = result
            scores[loss + "_" + mode] = by_panel
    return scores, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument("--output-dir", type=Path)
    out.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["mps", "cpu"], required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), STUDY, Path(__file__).resolve(), args.device)
    if args.output.exists() or digest(PRIOR) != LOCK:
        raise ValueError("Expected fresh output and fixed prior")
    torch.set_num_threads(2)
    times = {}
    prior = json.loads(PRIOR.read_text())
    data, base = timed(times, "prepare", load)
    if prior["results"]["base"] != base or scope(data, False) != prior["support"]["original"]:
        raise ValueError("Input or baseline drift")
    folds = fold_index(data["coverage"])
    meta, inventory = annotate(data)
    if len(training_pairs(meta["data-v3"])) != 800:
        raise ValueError("Short training support changed")
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    if sha != prior["model_sha256"]:
        raise ValueError("Model changed")
    cache = {}

    def encode(rows):
        return encoded(model, tok, [(query(r), None) for r in rows], cache, args.device, limit)
    timed(times, "first_batch", encode, data["coverage"][:BATCH_SIZE])
    vectors = {k: timed(times, "warm_" + k, encode, rows) for k, rows in data.items() if k != "data-v2"}
    heads, support = timed(times, "fit_predict", crossfit, vectors, meta, folds)
    results, error = timed(times, "evaluate", evaluate_all, data, base, prior["results"]["C"], heads)
    report = dict(scope="Existing synthetic train and development only, no encoder training.",
                  plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), prior_sha256=LOCK,
                  model_sha256=sha, device=str(next(model.parameters()).device), readout="CPU float64",
                  precision=str(next(model.parameters()).dtype), batch_size=BATCH_SIZE,
                  ridge=RIDGE_PENALTY, threshold=0., pair_weight=.05, variance_weight=1.,
                  inputs={k: panel_hash(data[k]) for k in vectors}, support=support, inventory=inventory,
                  timing_seconds=times, unique_inputs=len(cache), C_max_error=error,
                  visible_long={r["id"]: query(r) for r in data["long"] if r["label"] == "clarify"},
                  heads=heads, results=results)
    write(args.output, report)
    for name, r in results.items():
        print(name, r["long"]["whole"]["correct"], r["independent"]["whole"]["correct"],
              r["long"]["by_execution"]["clarify"]["correct"])


if __name__ == "__main__":
    main()
