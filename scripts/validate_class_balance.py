"""R15. Complete two-by-two-by-two fixed-weight experiment with all existing rows."""
import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from audit_long_studies import deltas
from replay_context_studies import EVIDENCE, ROOT, digest, write
from run_research_record import execute
from validate_template_attribution import (
    BATCH_SIZE, EVAL, KEYS, RIDGE_PENALTY, SNAPSHOT, PRIOR as R13, annotate, encoded, evaluate,
    fold_index, load, load_cached_model, panel_hash, query, timed, train_fold, weights,
)

STUDY = "class-balance"
PLAN = ROOT / "docs/plans/2026-12-12-class-balance.md"
PRIOR = EVIDENCE / "template-attribution-2026-12-12/results.json"
LOCK = "345fbba572d1497b674a926f96e9bbfce1844798284f3895616ece5a475403f0"
ARMS = tuple("".join(bits) for bits in product("01", repeat=3))


def fit(rows, x):
    row, y = weights(rows)
    template, _ = weights(rows, "template")
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["template"]].append(i)
    within = np.empty_like(x)
    for idx in groups.values():
        within[idx] = x[idx] - x[idx].mean(axis=0)
    fitted = {}
    for a, b in product("01", repeat=2):
        w = np.where(y > 0, template if a == "1" else row, template if b == "1" else row)
        if abs(w.sum()-1) > 1e-12 or abs(w @ y) > 1e-12:
            raise ValueError("Wrong binary class mass")
        mu = w @ x
        z = x - mu
        weighted = z.T * w
        gram, response = weighted @ z + RIDGE_PENALTY*np.eye(z.shape[1]), weighted @ y
        variance = (within.T * w) @ within
        for c in "01":
            coef = np.linalg.solve(gram + int(c)*variance, response)
            fitted[a+b+c] = (mu, coef)
    return fitted


def crossfit(meta, vectors, folds):
    out = {name: {"coverage": [None]*len(folds)} for name in ARMS}
    for slot in (*range(6), None):
        rows, x = train_fold(meta, vectors, folds, slot)
        for key, (mu, coef) in fit(rows, x).items():
            if slot is None:
                out[key].update({k: ((vectors[k]-mu) @ coef).tolist() for k in EVAL})
            else:
                held = [i for i, f in enumerate(folds) if f == slot]
                scores = (vectors["coverage"][held]-mu) @ coef
                for j, s in zip(held, scores.tolist(), strict=True):
                    out[key]["coverage"][j] = s
    return out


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
        raise ValueError("Prior drift or occupied output")
    torch.set_num_threads(2)
    times = {}
    prior = json.loads(PRIOR.read_text())
    if prior["prior_sha256"] != digest(R13):
        raise ValueError("R13 changed")
    anchors = {"000": prior["results"]["row"], "110": prior["results"]["template"],
               "001": json.loads(R13.read_text())["results"]["variance_pooled"]}
    data, base = timed(times, "prepare", load)
    meta, inv = annotate(data)
    folds = fold_index(data["coverage"])
    inputs = {k: panel_hash(rows) for k, rows in data.items() if k != "data-v2"}
    if inputs != prior["inputs"] or inv != prior["inventory"]:
        raise ValueError("Training/development mismatch")
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    if sha != prior["model_sha256"]:
        raise ValueError("Encoder changed")
    cache = {}

    def encode(rows):
        return encoded(model, tok, [(query(r), None) for r in rows], cache, args.device, limit)
    timed(times, "first_batch", encode, data["coverage"][:BATCH_SIZE])
    vectors = {k: timed(times, "warm_" + k, encode, data[k]) for k in inputs}
    margins = timed(times, "fit_predict", crossfit, meta, vectors, folds)
    results, errors = {}, {}
    for key, vals in margins.items():
        results[key] = {}
        for k in KEYS:
            score = evaluate(data[k], base[k], vals[k], k)
            if key in anchors:
                ref = anchors[key][k]
                error = max(abs(a-b) for a, b in zip(score["margins"], ref["margins"], strict=True))
                errors[key] = max(error, errors.get(key, 0.))
                if error > 1e-6 or score["predictions"] != ref["predictions"]:
                    raise ValueError("Historical reproduction failed")
            score["vs_C"] = {field: len(items) for field, items in deltas(anchors["000"][k], score).items()}
            results[key][k] = score
    write(args.output, dict(scope="Existing development panels only. Positive/negative masses and invariance.",
          plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), prior_sha256=LOCK, model_sha256=sha,
          device=str(next(model.parameters()).device), readout="CPU float64", batch_size=BATCH_SIZE,
          precision=str(next(model.parameters()).dtype), ridge=RIDGE_PENALTY, threshold=0.,
          inputs=inputs, timing_seconds=times, unique_inputs=len(cache), replication_errors=errors, results=results))
    for mode, r in results.items():
        print(mode, r["long"]["whole"]["correct"], r["independent"]["whole"]["correct"],
              r["long"]["by_execution"]["clarify"]["correct"])


if __name__ == "__main__":
    main()
