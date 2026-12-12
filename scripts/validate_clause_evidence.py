"""R16. Fixed full-input fits, lossless segmentation and out-of-fold deletion diagnostics."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from audit_long_studies import deltas
from replay_context_studies import EVIDENCE, ROOT, digest, write
from run_research_record import execute
from validate_class_balance import (
    BATCH_SIZE, EVAL, KEYS, RIDGE_PENALTY, SNAPSHOT, annotate, encoded, evaluate, fold_index, load,
    load_cached_model, panel_hash, query, timed, train_fold, weights,
)

STUDY = "clause-evidence"
PLAN = ROOT / "docs/plans/2026-12-12-clause-evidence.md"
PRIOR = EVIDENCE / "class-balance-2026-12-12/results.json"
LOCK = "0c57d06b2b8a855e52f05453aa744d2162933c7327937070dfca0378c6f10893"
DELIMS = set("，。？！；,?!;\n")
OPEN = dict(zip("“‘《「『（(", "”’》」』）)"))
VIEWS = ("full", "mean", "joint", "position")
SETTINGS = ("000", "101")


def clauses(text):
    if not text or not text.strip():
        raise ValueError("Empty query")
    stack, parts = [], []
    left, pending = 0, False
    for j, char in enumerate(text):
        if pending and char not in DELIMS and not char.isspace():
            parts.append(text[left:j])
            left, pending = j, False
        if char in OPEN:
            stack.append(OPEN[char])
        elif stack and char == stack[-1]:
            stack.pop()
        if not stack and char in DELIMS and text[left:j].strip("".join(DELIMS)+" \t\r"):
            pending = True
    parts.append(text[left:])
    if "".join(parts) != text or any(not p.strip() for p in parts):
        raise ValueError("Lossy segmentation")
    return parts


def fragments(parts):
    if len(parts) == 1:
        return None
    return ["".join(parts[1:]), "".join(parts[:-1])]


def representation(full, parts, cache, view):
    if view not in VIEWS or len(full) != len(parts):
        raise ValueError("Unknown representation or missing row")
    if view == "full":
        return full
    if view == "position":
        return np.stack([np.concatenate((cache[p[0], None], cache[p[-1], None])) for p in parts]) / np.sqrt(2.)
    means = np.stack([np.mean([cache[s, None] for s in p], axis=0, dtype=np.float64) for p in parts])
    pooled = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    return pooled if view == "mean" else np.column_stack([full, pooled]) / np.sqrt(2.)


def fit(rows, x, setting):
    if setting not in SETTINGS:
        raise ValueError("Not a registered fit")
    w, y = weights(rows)
    if setting == "101":
        w = np.where(y > 0, weights(rows, "template")[0], w)
    mu = w @ x
    z = x - mu
    wz = z.T*w
    gram = wz @ z + RIDGE_PENALTY*np.eye(z.shape[1])
    if setting == "101":
        by_group = defaultdict(list)
        for j, r in enumerate(rows):
            by_group[r["template"]].append(j)
        variation = np.empty_like(x)
        for indices in by_group.values():
            variation[indices] = x[indices] - x[indices].mean(axis=0)
        gram += (variation.T*w) @ variation
    return mu, np.linalg.solve(gram, wz @ y)


def predict(meta, vectors, folds, setting, parts, cache, deletion):
    scores = {k: [None]*len(vectors[k]) for k in KEYS}
    omitted = {k: [None]*len(vectors[k]) for k in KEYS} if deletion else {}
    for slot in (*range(6), None):
        rows, x = train_fold(meta, vectors, folds, slot)
        mu, v = fit(rows, x, setting)
        panels = ({k: list(range(len(vectors[k]))) for k in EVAL} if slot is None else
                  {"coverage": [i for i, f in enumerate(folds) if f == slot]})
        for k, idx in panels.items():
            output = (vectors[k][idx]-mu) @ v
            if not np.isfinite(output).all():
                raise ValueError("Invalid margins")
            for i, s in zip(idx, output.tolist(), strict=True):
                scores[k][i] = s
                if deletion and (texts := fragments(parts[k][i])):
                    reduced = np.stack([cache[t, None] for t in texts])
                    omitted[k][i] = ((reduced-mu) @ v).tolist()
    return scores, omitted


def overlap(parts, folds):
    out = {}
    for slot in (*range(6), None):
        train = [p for p, f in zip(parts["coverage"], folds, strict=True) if f != slot]
        train += parts["long_train"] + parts["data-v3"]
        seen = {s.strip() for p in train for s in p}
        seen_text = {"".join(p) for p in train}
        panels = ({k: parts[k] for k in EVAL} if slot is None else
                  {f"fold{slot}": [p for p, f in zip(parts["coverage"], folds, strict=True) if f == slot]})
        for k, rows in panels.items():
            out[k] = dict(total=len(rows), repeated_full=sum("".join(p) in seen_text for p in rows),
                          any_shared=sum(any(s.strip() in seen for s in p) for p in rows),
                          all_shared=sum(all(s.strip() in seen for s in p) for p in rows))
            if out[k]["repeated_full"]:
                raise ValueError("Repeated query outside fit")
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
        raise ValueError("Unexpected prior or output path")
    torch.set_num_threads(2)
    times = {}
    prior = json.loads(PRIOR.read_text())
    data, base = timed(times, "prepare", load)
    meta, _ = annotate(data)
    folds = fold_index(data["coverage"])
    inputs = {k: panel_hash(rows) for k, rows in data.items() if k != "data-v2"}
    if inputs != prior["inputs"]:
        raise ValueError("Source changed")
    parts = {k: [clauses(query(r)) for r in data[k]] for k in inputs}
    reuse = overlap(parts, folds)
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    if sha != prior["model_sha256"]:
        raise ValueError("Encoder changed")
    cache = {}

    def encode(texts):
        return encoded(model, tok, [(s, None) for s in texts], cache, args.device, limit)
    timed(times, "first_batch", encode, ["".join(p) for p in parts["coverage"][:BATCH_SIZE]])
    full = {k: timed(times, "warm_full_"+k, encode, ["".join(p) for p in rows]) for k, rows in parts.items()}
    counts = {"full": len(cache)}
    results, errors, deletions = {}, {}, {}
    for view in VIEWS:
        if view == "mean":
            for k, rows in parts.items():
                timed(times, "warm_clauses_"+k, encode, list(dict.fromkeys(s for p in rows for s in p)))
            counts["with_clauses"] = len(cache)
        vectors = {k: representation(full[k], rows, cache, view) for k, rows in parts.items()}
        for setting in SETTINGS:
            key = view + "_" + setting
            scores, _ = timed(times, "fit_"+key, predict, meta, vectors, folds, setting, parts, cache, False)
            results[key] = {}
            for k, values in scores.items():
                ref = prior["results"][setting][k]
                score = evaluate(data[k], base[k], values, k)
                if view == "full":
                    diff = max(abs(a-b) for a, b in zip(values, ref["margins"], strict=True))
                    errors[setting] = max(errors.get(setting, 0.), diff)
                    if diff > 1e-6 or score["predictions"] != ref["predictions"]:
                        raise ValueError("Original scores changed")
                for field, old in (("vs_full", ref), ("vs_C", prior["results"]["000"][k])):
                    score[field] = {name: len(ids) for name, ids in deltas(old, score).items()}
                results[key][k] = score
    for k in KEYS:
        reduced = list(dict.fromkeys(t for p in parts[k] for t in (fragments(p) or [])))
        if reduced:
            timed(times, "warm_deletion_"+k, encode, reduced)
    counts["with_deletions"] = len(cache)
    for setting in SETTINGS:
        scores, omissions = timed(times, "diagnose_"+setting, predict, meta, full, folds, setting, parts, cache, True)
        if any(scores[k] != results["full_"+setting][k]["margins"] for k in KEYS):
            raise ValueError("Diagnostic fit drift")
        deletions[setting] = omissions
    write(args.output, dict(scope="Existing synthetic development materials. Deletions are diagnostic only.",
          plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), prior_sha256=LOCK, model_sha256=sha,
          device=str(next(model.parameters()).device), readout="CPU float64", batch_size=BATCH_SIZE,
          precision=str(next(model.parameters()).dtype), ridge=RIDGE_PENALTY, threshold=0.,
          inputs=inputs, timing_seconds=times, unique_inputs=counts, replication_errors=errors, results=results,
          clauses={k:parts[k] for k in KEYS}, coverage_folds=folds, overlap=reuse, deletions=deletions))
    for name, r in results.items():
        print(name, r["long"]["whole"]["correct"], r["independent"]["whole"]["correct"],
              r["long"]["by_execution"]["clarify"]["correct"], r["coverage"]["correct"])


if __name__ == "__main__":
    main()
