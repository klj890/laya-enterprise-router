"""Train-only factorial differences for the existing paired question/history material."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from enterprise_router.runtime import LABELS
from validate_context_controls import (
    BATCH_SIZE, PAIR_WEIGHT, RIDGE_PENALTY, ROOT, SNAPSHOT, binding_groups, collect,
    contrasts, digest, encoded, fit_readout, inputs, load_cached_model, measure, panel_hash,
    predict, prepare, task_and_evidence, timed,
)

PLAN = ROOT / "docs/plans/2026-12-12-joint-supervision.md"
REFERENCE = ROOT / "reports/evidence/context-controls-2026-12-12.json"


def squares(rows):
    grids = defaultdict(dict)
    for i, row in enumerate(rows):
        if row["split"] != "train":
            raise ValueError("Only train records may supply contrasts")
        coordinate = task_and_evidence(row)
        grid = grids[row["scenario_family_id"]]
        if coordinate in grid:
            raise ValueError("Duplicate question/history cell")
        grid[coordinate] = i
    result = []
    for grid in grids.values():
        for h1, h2 in combinations(sorted({h for _, h in grid if h}), 2):
            common = sorted({q for q, h in grid if h == h1 and (q, h2) in grid})
            for q1, q2 in combinations(common, 2):
                indices = tuple(grid[q, h] for q in (q1, q2) for h in (h1, h2))
                a, b, c, d = [rows[i]["label"] for i in indices]
                if a != b and a != c and b != d and c != d:
                    result.append(indices)
    return result


def interaction(values, groups):
    a, b, c, d = np.asarray(groups).T
    return ((values[a] - values[b]) - (values[c] - values[d])) / 2


def fit_joint(features, rows, pairs, groups):
    if not groups:
        raise ValueError("No complete training contrasts")
    counts = Counter(r["request_id"] for r in rows)
    weights = np.array([1.0 / (counts[r["request_id"]] * len(counts)) for r in rows])
    targets = np.eye(len(LABELS))[[LABELS.index(r["label"]) for r in rows]]
    x_mean, y_mean = weights @ features, weights @ targets
    x, y = features - x_mean, targets - y_mean
    weighted = x.T * weights
    covariance, response = weighted @ x, weighted @ y
    left, right = np.asarray(pairs).T
    for dx, dy in ((x[right] - x[left], y[right] - y[left]),
                   (interaction(x, groups), interaction(y, groups))):
        delta = dx.T * (PAIR_WEIGHT / len(dx))
        covariance += delta @ dx
        response += delta @ dy
    covariance.flat[::covariance.shape[0] + 1] += RIDGE_PENALTY
    coefficients = np.linalg.solve(covariance, response)
    return lambda values: (values - x_mean) @ coefficients + y_mean


def compare(data, vectors):
    base, extra, binding = data["base"], data["folds"], data["binding_train"]
    families = list(dict.fromkeys(r["scenario_family_id"] for r in binding))
    fold = {family: n % 4 for n, family in enumerate(families)}
    assignments = [fold[r["scenario_family_id"]] for r in binding]
    outputs = {arm: {"binding_oof": [None] * len(binding)} for arm in ("baseline", "joint")}
    counts = []
    for slot in (0, 1, 2, 3, None):
        seen = [i for i, f in enumerate(assignments) if f != slot]
        train = [binding[i] for i in seen]
        groups = [tuple(i + len(base) for i in g) for g in squares(train)]
        pairs = contrasts(extra, len(base) + len(train))
        counts.append(len(groups))
        rows = base + train + extra
        features = np.concatenate([vectors["base"], vectors["binding_train"][seen], vectors["folds"]])
        heads = {"baseline": fit_readout(features, rows, pairs=pairs, pair_weight=PAIR_WEIGHT),
                 "joint": fit_joint(features, rows, pairs, groups)}
        for name, head in heads.items():
            if slot is None:
                for key in ("short", "long", "free", "binding", "independent"):
                    outputs[name][key] = predict(head, vectors[key])
            else:
                held = [i for i, f in enumerate(assignments) if f == slot]
                actions = predict(head, vectors["binding_train"][held])
                for i, action in zip(held, actions, strict=True):
                    outputs[name]["binding_oof"][i] = action
    return outputs, counts, fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("New output required")
    reference = json.loads(REFERENCE.read_text())
    data = prepare()
    if {k: panel_hash(v) for k, v in data.items()} != reference["rows_sha256"]:
        raise ValueError("Input drift from previous study")
    times = {}
    torch.set_num_threads(2)
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    cache = {}

    def encode(rows):
        return encoded(model, tok, inputs(rows, "joint"), cache, args.device, limit)

    timed(times, "first_batch", encode, data["base"][:BATCH_SIZE])
    vectors = {k: timed(times, "warm_cached_" + k, encode, rows) for k, rows in data.items()}
    predictions, counts, folds = timed(times, "fit_predict", compare, data, vectors)
    results, checked = {}, 0
    for arm, panels in predictions.items():
        results[arm] = {}
        for key, actions in panels.items():
            rows = data["binding_train" if key == "binding_oof" else key]
            if arm == "baseline" and key != "binding_oof":
                previous = reference["results"]["binding_joint"][key]["predictions"]
                if [(r["id"], a) for r, a in zip(rows, actions, strict=True)] != [
                        (p["id"], p["final_action"]) for p in previous]:
                    raise ValueError(f"Previous decisions changed for {key}")
                checked += len(actions)
            score = measure(rows, actions, predictions["baseline"][key], key)
            if key.startswith("binding"):
                score["matched_histories"] = binding_groups(rows, actions)
            if key == "independent":
                panel = collect(rows, actions)
                for name in ("anchors", "focus", "request_completion"):
                    score[name] = panel[name]
            results[arm][key] = score
        print(arm, {key: v["correct"] for key, v in results[arm].items()})
    result = dict(scope="Known synthetic development data, train-only supervision", code_sha256=digest(Path(__file__)),
                  plan_sha256=digest(PLAN), reference_sha256=digest(REFERENCE), baseline_verified=checked,
                  rows_sha256=reference["rows_sha256"], model_sha256=sha, device=str(next(model.parameters()).device),
                  precision=str(next(model.parameters()).dtype), readout="CPU float64", batch_size=BATCH_SIZE,
                  timing_seconds=times, unique_inputs=len(cache), weight=PAIR_WEIGHT, ridge=RIDGE_PENALTY,
                  squares_per_fold_and_full=counts, family_folds=folds, results=results)
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
