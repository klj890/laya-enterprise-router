"""R14: decompose and perturb a fixed linear score without changing any corpus."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from audit_long_studies import deltas
from replay_context_studies import EVIDENCE, ROOT, digest, write
from run_research_record import execute
from validate_clarification_contrasts import (
    BATCH_SIZE, EVAL, KEYS, RIDGE_PENALTY, SNAPSHOT, SOURCES, annotate, encoded, evaluate, fold_index,
    load, load_cached_model, panel_hash, query, timed,
)

STUDY = "template-attribution"
PLAN = ROOT / "docs/plans/2026-12-12-template-attribution.md"
PRIOR = EVIDENCE / "clarification-contrasts-2026-12-12/results.json"
LOCK = "c60a8f45697f3b30f0c81d9fc43a8c64e859bcdbe008ea17d0fbc3f137f0b9fd"
MODES = ("row", "source", "template", "nested")


def weights(rows, mode="row", half=None):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Only training rows")
    groups = [r["template"] for r in rows]
    y = np.array([1. if r["label"] == "clarify" else -1. for r in rows])
    if mode not in MODES or set(y) != {-1., 1.} or (half is not None and (half not in groups or mode != "row")):
        raise ValueError("Invalid weighting scheme or support")
    labels = {}
    classes, sources, templates = Counter(y), Counter(), Counter(groups)
    by_class, by_source = defaultdict(set), defaultdict(set)
    for t, g, row in zip(y, groups, rows, strict=True):
        u = g.split("/")[0]
        if labels.setdefault(g, row["label"]) != row["label"] or row["label"] not in ("clarify", "retrieve", "skip"):
            raise ValueError("Template label mismatch")
        sources[t, u] += 1
        by_class[t].add(u)
        by_source[t, u].add(g)
    totals = {t: sum(len(by_source[t, u]) for u in by_class[t]) for t in classes}
    w = np.empty(len(y))
    for i, (t, g) in enumerate(zip(y, groups, strict=True)):
        u = g.split("/")[0]
        denom = dict(row=classes[t], source=len(by_class[t])*sources[t, u],
                     template=totals[t]*templates[g],
                     nested=len(by_class[t])*len(by_source[t, u])*templates[g])
        w[i] = .5 / denom[mode]
    if half is not None:
        w[np.array(groups) == half] *= .5
        for t in classes:
            w[y == t] *= .5 / w[y == t].sum()
    if not (np.all(w > 0) and abs(w.sum()-1) < 1e-12 and abs(w @ y) < 1e-12):
        raise ValueError("Wrong class mass")
    return w, y


def solve(x, rows, mode="row", half=None, explain=False):
    if len(rows) != len(x):
        raise ValueError("Training feature count mismatch")
    w, y = weights(rows, mode, half)
    mean = w @ x
    z = x - mean
    rhs = z.T * w
    gram = rhs @ z + RIDGE_PENALTY*np.eye(z.shape[1])
    v = np.linalg.solve(gram, rhs @ y)
    if not explain:
        return mean, v
    groups = sorted({r["template"] for r in rows})
    lookup = {g: i for i, g in enumerate(groups)}
    membership = np.eye(len(groups))[[lookup[r["template"]] for r in rows]]
    direct = np.linalg.solve(gram, rhs @ (y[:, None] * membership))
    residual = rhs @ ((y - z @ v)[:, None]*membership)/RIDGE_PENALTY
    return mean, v, groups, direct, residual


def train_fold(meta, vectors, folds, slot):
    seen = [j for j, f in enumerate(folds) if f != slot]
    rows = [meta["coverage"][i] for i in seen] + meta["long_train"] + meta["data-v3"]
    x = np.concatenate([vectors["coverage"][seen], vectors["long_train"], vectors["data-v3"]]).astype(np.float64)
    return rows, x


def score_all(meta, vectors, folds, mode):
    values = {"coverage": [None]*len(folds)}
    masses = {}
    for slot in (*range(6), None):
        rows, x = train_fold(meta, vectors, folds, slot)
        mu, v = solve(x, rows, mode)
        w, _ = weights(rows, mode)
        mass = defaultdict(float)
        for r, weight in zip(rows, w, strict=True):
            mass[r["template"]] += float(weight)
        masses[str(slot)] = dict(mass)
        if slot is None:
            values.update({k: ((vectors[k]-mu) @ v).tolist() for k in EVAL})
        else:
            held = [i for i, f in enumerate(folds) if f == slot]
            if any(meta["coverage"][i]["template"] in mass for i in held):
                raise ValueError("Fold leak")
            for j, s in zip(held, ((vectors["coverage"][held]-mu) @ v).tolist(), strict=True):
                values["coverage"][j] = s
    return values, masses


def explain(meta, vectors, folds, results):
    rows, x = train_fold(meta, vectors, folds, None)
    mu, v, groups, direct, residual = solve(x, rows, explain=True)
    contributions, half, errors = {}, {}, {}
    for k in EVAL:
        q = vectors[k]-mu
        c1, c2 = q @ direct, q @ residual
        score = np.asarray(results["row"][k]["margins"])
        err = max(np.max(np.abs(out-score)) for out in (q @ v, c1.sum(axis=1), c2.sum(axis=1)))
        if not np.isfinite(err) or err > 1e-8:
            raise ValueError("Reconstruction failed")
        errors[k] = float(err)
        contributions[k] = dict(F38=c1.tolist(), F39=c2.tolist())
    for g in groups:
        other_mu, other_v = solve(x, rows, half=g)
        half[g] = {k: ((vectors[k]-other_mu) @ other_v).tolist() for k in EVAL}
    return dict(groups=groups, contributions=contributions, half_margins=half, max_errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path)
    output.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["mps", "cpu"], required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), STUDY, Path(__file__).resolve(), args.device)
    if args.output.exists() or digest(PRIOR) != LOCK:
        raise ValueError("Output exists or wrong prior")
    torch.set_num_threads(2)
    prior = json.loads(PRIOR.read_text())
    ref = prior["results"]["plain_pooled"]
    times = {}
    data, base = timed(times, "prepare", load)
    folds = fold_index(data["coverage"])
    meta, inventory = annotate(data)
    inputs = {k: panel_hash(rows) for k, rows in data.items() if k != "data-v2"}
    if inputs != prior["inputs"] or inventory != prior["inventory"] or len(inventory) != 45:
        raise ValueError("Source changed")
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    if sha != prior["model_sha256"]:
        raise ValueError("Encoder changed")
    cache = {}

    def encode(rows):
        return encoded(model, tok, [(query(r), None) for r in rows], cache, args.device, limit)
    timed(times, "first_batch", encode, data["coverage"][:BATCH_SIZE])
    vectors = {k: timed(times, "warm_" + k, encode, data[k]) for k in inputs}
    results, mass = {}, {}
    baseline_error = 0.
    for mode in MODES:
        margins, mass[mode] = timed(times, "fit_" + mode, score_all, meta, vectors, folds, mode)
        results[mode] = {}
        for k in KEYS:
            score = evaluate(data[k], base[k], margins[k], k)
            if mode == "row":
                error = max(abs(a-b) for a, b in zip(score["margins"], ref[k]["margins"], strict=True))
                baseline_error = max(baseline_error, error)
                if baseline_error > 1e-6 or score["predictions"] != ref[k]["predictions"]:
                    raise ValueError("Prior replay drift")
            score["vs_C"] = {field: len(items) for field, items in deltas(ref[k], score).items()}
            results[mode][k] = score
    attribution = timed(times, "attribution", explain, meta, vectors, folds, results)
    report = dict(scope="Development only. R13 plain pooled weighted ridge with all train rows retained.",
                  plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), prior_sha256=LOCK,
                  model_sha256=sha, device=str(next(model.parameters()).device), readout="CPU float64",
                  precision=str(next(model.parameters()).dtype), batch_size=BATCH_SIZE,
                  ridge=RIDGE_PENALTY, threshold=0., inputs=inputs, inventory=inventory,
                  timing_seconds=times, unique_inputs=len(cache), baseline_max_error=baseline_error,
                  mass_by_fold=mass, results=results, attribution=attribution)
    write(args.output, report)
    print("Max decomposition error", max(attribution["max_errors"].values()))
    for mode, r in results.items():
        print(mode, r["long"]["whole"]["correct"], r["independent"]["whole"]["correct"],
              r["long"]["by_execution"]["clarify"]["correct"])


if __name__ == "__main__":
    main()
