"""Test separately fitted clarification triggers against fixed routing decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch

from audit_long_studies import deltas
from run_research_record import execute
from validate_context_dispatch import (
    EVAL, BATCH_SIZE, RIDGE_PENALTY, ROOT, SNAPSHOT, check_overlap, digest, encoded, fold_index,
    load_cached_model, panel_hash, prepare, query, timed,
)
from validate_task_evidence_mask import fit_relevance_scores
from validate_template_transfer import binding_groups, collect, pair_metrics, request_scores, score_predictions

PLAN = ROOT / "docs/plans/2026-12-12-missing-arguments.md"
GATE = ROOT / "reports/evidence/evidence-gate-2026-12-12/results.json"
PRIOR = ROOT / "reports/evidence/context-dispatch-2026-12-12/results.json"
INVENTORY = ROOT / "reports/evidence/missing-inventory-2026-12-12.json"
LOCK = "5097a0692ff338e5fa274640530f31080e25ea368032fa49fb98e34d373d8e91"
SOURCES = {"A": (), "B": ("data-v2",), "C": ("data-v3",), "D": ("data-v2", "data-v3"),
           "E": ("data-v2", "data-v3")}
KEYS = ("coverage", *EVAL)


def text(row, strip):
    q = query(row)
    if strip:
        q = " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in q).split())
    return q


def load():
    if digest(GATE) != LOCK:
        raise ValueError("Previous gate evidence drift")
    gate, prior, inventory = [json.loads(p.read_text()) for p in (GATE, PRIOR, INVENTORY)]
    data, _ = prepare()
    if digest(PRIOR) != gate["prior_sha256"] or {k: panel_hash(v) for k, v in data.items()} != prior["rows_sha256"]:
        raise ValueError("Data changed")
    for source in SOURCES["D"]:
        rows = list(map(json.loads, (ROOT / source / "train.jsonl").read_text().splitlines()))
        if panel_hash(rows) != inventory["inputs"][source]:
            raise ValueError("Training inventory drift")
        data[source] = [dict(r, request_id=r.get("request_id", r["id"]),
                             scenario_family_id=r.get("scenario_family_id", r["group_id"]),
                             conversation_id=r.get("conversation_id", r["group_id"])) for r in rows]
    all_train = [r for k in ("coverage", "long_train", *SOURCES["D"]) for r in data[k]]
    if any(r["split"] != "train" for r in all_train):
        raise ValueError("Training sources only")
    check_overlap(all_train, [r for k in EVAL for r in data[k]])
    check_overlap(data["coverage"], data["long_train"] + data["data-v2"] + data["data-v3"])
    base = {k: gate["results"]["both"][k] for k in EVAL}
    base["coverage"] = dict(prior["results"]["ridge"]["coverage"], use_mask=[False] * len(data["coverage"]))
    for key in KEYS:
        if [(r["id"], r["label"]) for r in data[key]] != [
                (p["id"], p["gold_action"]) for p in base[key]["predictions"]]:
            raise ValueError("Reference order changed")
    return data, base


def scope(data, strip):
    vals = {k: [text(r, strip) for r in rows] for k, rows in data.items()}
    keys = ("coverage", "long_train", *SOURCES["D"])
    duplicates = {a + "/" + b: len(set(vals[a]) & set(vals[b])) for i, a in enumerate(keys) for b in keys[i+1:]}
    train = {q for k in keys for q in vals[k]}
    return dict(duplicates=duplicates, overlap={k: sum(q in train for q in vals[k]) for k in EVAL},
                sha256={k: panel_hash(v) for k, v in vals.items()})


def train(data, vectors, sources, seen):
    rows = [data["coverage"][i] for i in seen]
    values = [vectors["coverage"][seen]]
    for k in ("long_train", *sources):
        rows.extend(data[k])
        values.append(vectors[k])
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Non-training source")
    return fit_relevance_scores(np.concatenate(values), np.array([r["label"] == "clarify" for r in rows]))


def margins(data, vectors, sources, folds):
    out = {"coverage": [None] * len(folds)}
    for slot in (*range(6), None):
        seen = [i for i, f in enumerate(folds) if slot != f]
        score = train(data, vectors, sources, seen)
        if slot is None:
            out.update({k: score(vectors[k]).tolist() for k in EVAL})
        else:
            held = [i for i, f in enumerate(folds) if slot == f]
            for i, s in zip(held, score(vectors["coverage"][held]).tolist(), strict=True):
                out["coverage"][i] = s
    return out


def intervene(original, used, score):
    return "clarify" if not used and score >= 0 else original


def evaluate(rows, ref, scores, k):
    actions = [intervene(p["final_action"], used, score)
               for p, used, score in zip(ref["predictions"], ref["use_mask"], scores, strict=True)]
    grouped = k in ("long", "independent", "direct")
    result = score_predictions(rows, actions, group_by_request=grouped)
    result.update(total=len(rows), correct=sum(r["label"] == a for r, a in zip(rows, actions, strict=True)),
                  margins=scores, newly_clarified=Counter(p["gold_action"] for p, a in
                  zip(ref["predictions"], actions, strict=True) if a != p["final_action"]),
                  history_unchanged=sum(ref["use_mask"]))
    result["vs_base"] = {field: len(v) for field, v in deltas(ref, result).items()}
    if grouped:
        outcomes = request_scores(rows, actions)
        result["whole"] = dict(correct=sum(outcomes.values()), total=len(outcomes))
    if k == "independent":
        metrics = collect(rows, actions)
        result.update(focus=metrics["focus"], anchors=metrics["anchors"])
    if k == "free":
        result["pairs"] = pair_metrics(rows, actions)["pairs"]
    if k == "binding":
        result["matched_histories"] = binding_groups(rows, actions)
    if k == "coverage":
        families = Counter()
        for row, a in zip(rows, actions, strict=True):
            families[row["scenario_family_id"]] += row["label"] == a
        result["family_hits"] = families
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output-dir", type=Path)
    group.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), "missing-arguments", Path(__file__).resolve(), args.device)
    if args.output.exists():
        parser.error("Use a new output path")
    torch.set_num_threads(2)
    times = {}
    data, base = timed(times, "prepare", load)
    folds = fold_index(data["coverage"])
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    cache = {}
    def encode(rows, strip):
        return encoded(model, tok, [(text(r, strip), None) for r in rows], cache, args.device, limit)
    timed(times, "first_batch", encode, data["coverage"][:BATCH_SIZE], False)
    results, support = {"base": base}, {}
    for mode, strip in (("original", False), ("no_punctuation", True)):
        support[mode] = scope(data, strip)
        vectors = {k: timed(times, "warm_" + mode + "_" + k, encode, rows, strip) for k, rows in data.items()}
        for arm, sources in SOURCES.items():
            if (arm == "E") != strip:
                continue
            scores = timed(times, "fit_" + arm, margins, data, vectors, sources, folds)
            results[arm] = {k: evaluate(data[k], base[k], scores[k], k) for k in KEYS}
    report = dict(scope="Train and already inspected development data only", code_sha256=digest(Path(__file__)),
                  plan_sha256=digest(PLAN), prior_sha256=LOCK, inventory_sha256=digest(INVENTORY),
                  model_sha256=sha, device=str(next(model.parameters()).device), precision=str(next(model.parameters()).dtype),
                  readout="CPU float64", ridge=RIDGE_PENALTY, threshold=0., batch_size=BATCH_SIZE, support=support,
                  sources=SOURCES, timing_seconds=times, unique_inputs=len(cache), results=results)
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")
    for arm, scores in results.items():
        print(arm, scores["long"]["whole"], scores["long"].get("newly_clarified"), scores["independent"]["whole"])


if __name__ == "__main__":
    main()
