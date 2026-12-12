"""Separate rule ownership switches from irrelevant note changes using existing rows."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from validate_joint_supervision import (
    ROOT, SNAPSHOT, BATCH_SIZE, PAIR_WEIGHT, RIDGE_PENALTY, binding_groups, collect, contrasts,
    digest, encoded, fit_joint, fit_readout, inputs, load_cached_model, measure, panel_hash, predict,
    prepare, squares, timed,
)

PLAN = ROOT / "docs/plans/2026-12-12-note-control.md"
PRIOR = ROOT / "reports/evidence/joint-supervision-2026-12-12.json"
LOCK = "250fc065e27eb223dff2a5b1452e747944e82da176b225162637dabd5f9a3cf5"
ARMS = ("baseline", "joint", "absent", "present", "mixed", "invariant")
PANELS = ("short", "long", "free", "binding", "independent")


def note_pairs(rows):
    by_family = defaultdict(list)
    for i, r in enumerate(rows):
        by_family[r["scenario_family_id"]].append(i)
    pairs = []
    for indices in by_family.values():
        for i in indices:
            if rows[i]["distractor"]:
                continue
            first = rows[i]["state"]
            matches = []
            for j in indices:
                last = rows[j]["state"]
                if (rows[j]["distractor"] and last[1:] == first[1:]
                        and first[0]["role"] == last[0]["role"] == "user"
                        and first[0]["content"] in [s + "。" for s in last[0]["content"].split("。") if s]):
                    matches.append(j)
            if len(matches) != 1:
                raise ValueError("Expected exactly one same-rule note intervention")
            j = matches[0]
            if rows[i]["label"] != rows[j]["label"]:
                raise ValueError("An irrelevant note changed the gold label")
            pairs.append((i, j))
    if sorted(i for pair in pairs for i in pair) != list(range(len(rows))):
        raise ValueError("Every row must have exactly one match")
    return pairs


def supervision(rows, offset):
    groups = {"absent": [], "present": [], "mixed": [], "joint": []}
    for group in squares(rows):
        flags = [rows[i]["distractor"] for i in group]
        if flags[:2] != flags[2:]:
            raise ValueError("Mismatched note conditions within a history")
        kind = "present" if all(flags) else "mixed" if any(flags) else "absent"
        indices = tuple(offset + i for i in group)
        groups[kind].append(indices)
        groups["joint"].append(indices)
    groups["invariant"] = [(offset + i, offset + j) for i, j in note_pairs(rows)]
    return groups


def diagnostics(rows, actions):
    if len(rows) != len(actions) or None in actions:
        raise ValueError("Incomplete predictions")
    hit = [a == r["label"] for r, a in zip(rows, actions, strict=True)]
    paired = note_pairs(rows)
    report = {"note": dict(total=len(paired), changed=sum(actions[i] != actions[j] for i, j in paired),
                           both_correct=sum(hit[i] and hit[j] for i, j in paired),
                           lost=sum(hit[i] and not hit[j] for i, j in paired),
                           gained=sum(not hit[i] and hit[j] for i, j in paired))}
    grouped = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        key = row["scenario_family_id"], row["state"][-1]["content"]
        grouped[key][row["distractor"]].append(i)
    full = Counter()
    for block in grouped.values():
        if set(block) != {False, True} or any(len(values) != 2 for values in block.values()):
            raise ValueError("Missing ownership or note condition")
        kinds = []
        for flag, (i, j) in block.items():
            labels = {rows[i]["label"], rows[j]["label"]}
            if labels not in ({"retrieve", "skip"}, {"clarify"}):
                raise ValueError("Unexpected ownership actions")
            kind = "switch" if len(labels) == 2 else "stable"
            kinds.append(kind)
            part = report.setdefault(("present_" if flag else "absent_") + kind, Counter())
            part["total"] += 1
            part["both_correct"] += hit[i] and hit[j]
            part["changed"] += actions[i] != actions[j]
        if len(set(kinds)) != 1:
            raise ValueError("Mismatched ownership contrasts")
        if kinds[0] == "switch":
            full["total"] += 1
            full["correct"] += all(hit[i] for values in block.values() for i in values)
    report["four"] = full
    return report


def run(data, vectors):
    base, extra, binding = data["base"], data["folds"], data["binding_train"]
    folds = {f: i % 4 for i, f in enumerate(dict.fromkeys(r["scenario_family_id"] for r in binding))}
    indices = [folds[r["scenario_family_id"]] for r in binding]
    output = {arm: {"binding_oof": [None] * len(binding)} for arm in ARMS}
    counts = []
    for slot in (0, 1, 2, 3, None):
        seen = [i for i, f in enumerate(indices) if f != slot]
        held = [i for i, f in enumerate(indices) if f == slot]
        train = [binding[i] for i in seen]
        sets = supervision(train, len(base))
        counts.append({k: len(v) for k, v in sets.items()})
        rows = base + train + extra
        pairs = contrasts(extra, len(base) + len(train))
        features = np.concatenate([vectors["base"], vectors["binding_train"][seen], vectors["folds"]])
        for arm in ARMS:
            if arm in ("baseline", "invariant"):
                stable = sets["invariant"] if arm == "invariant" else ()
                head = fit_readout(features, rows, pairs=pairs, pair_weight=PAIR_WEIGHT,
                                   stable_pairs=stable, stable_weight=PAIR_WEIGHT)
            else:
                head = fit_joint(features, rows, pairs, sets[arm])
            if slot is None:
                output[arm].update({key: predict(head, vectors[key]) for key in PANELS})
            else:
                actions = predict(head, vectors["binding_train"][held])
                for i, a in zip(held, actions, strict=True):
                    output[arm]["binding_oof"][i] = a
    return output, counts, folds


def evaluate(data, predictions, prior):
    results = {}
    checked = 0
    for arm, panels in predictions.items():
        results[arm] = {}
        for key, actions in panels.items():
            rows = data["binding_train" if key == "binding_oof" else key]
            score = measure(rows, actions, predictions["baseline"][key], key)
            if arm in ("baseline", "joint"):
                if score["predictions"] != prior["results"][arm][key]["predictions"]:
                    raise ValueError(f"Prior decisions drifted in {arm}/{key}")
                checked += len(rows)
            if key.startswith("binding"):
                score["matched_histories"] = binding_groups(rows, actions)
                score["diagnostics"] = diagnostics(rows, actions)
            if key == "independent":
                panel = collect(rows, actions)
                for name in ("anchors", "focus", "request_completion"):
                    score[name] = panel[name]
            results[arm][key] = score
    return results, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    if digest(PRIOR) != LOCK:
        raise ValueError("Previous evidence changed")
    prior = json.loads(PRIOR.read_text())
    data = prepare()
    if (digest(ROOT / "scripts/validate_joint_supervision.py") != prior["code_sha256"]
            or {k: panel_hash(v) for k, v in data.items()} != prior["rows_sha256"]):
        raise ValueError("Training or development inputs changed")
    times = {}
    torch.set_num_threads(2)
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    cache = {}

    def encode(rows):
        return encoded(model, tok, inputs(rows, "joint"), cache, args.device, limit)

    timed(times, "first_batch", encode, data["base"][:BATCH_SIZE])
    vectors = {k: timed(times, "warm_cached_" + k, encode, rows) for k, rows in data.items()}
    predictions, counts, folds = timed(times, "fit_predict", run, data, vectors)
    if folds != prior["family_folds"] or sha != prior["model_sha256"]:
        raise ValueError("Model or fold assignments changed")
    results, checked = evaluate(data, predictions, prior)
    result = dict(scope="Synthetic training and known development panels only", code_sha256=digest(Path(__file__)),
                  plan_sha256=digest(PLAN), reference_sha256=LOCK, verified_predictions=checked,
                  rows_sha256=prior["rows_sha256"], model_sha256=sha, device=str(next(model.parameters()).device),
                  precision=str(next(model.parameters()).dtype), readout="CPU float64", batch_size=BATCH_SIZE,
                  timing_seconds=times, unique_inputs=len(cache), weight=PAIR_WEIGHT, ridge=RIDGE_PENALTY,
                  contrasts_per_fold_and_full=counts, family_folds=folds, results=results)
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    for arm, scores in results.items():
        print(arm, [scores[k]["diagnostics"]["four"] for k in ("binding_oof", "binding")])


if __name__ == "__main__":
    main()
