"""R17. Reopen three-way action selection on fixed short, long and held-template panels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from audit_long_studies import deltas
from enterprise_router.runtime import LABELS, checkpoint_artifact_hashes, load_agent, load_questions
from replay_context_studies import EVIDENCE, ROOT, digest, write
from run_research_record import execute
from short_evidence_panel import check_overlap, panel
from validate_cached_semantic_encoder import task_and_evidence
from validate_context_transfer import MODEL, examples, panel_hash, timed
from validate_frozen_encoder import BATCH_SIZE, RIDGE_PENALTY, embed, fit_readout
from validate_missing_arguments import (
    KEYS, binding_groups, collect, fold_index, load, pair_metrics, request_scores, score_predictions,
)

STUDY = "three-way-reopening"
PLAN = ROOT / "docs/plans/2026-12-12-three-way-reopening.md"
LOCKS = {
    "clause-evidence-2026-12-12/results": "d3ba482b4fd2a64378f32ede93f47a966127f70ad8029e97663e8094fb7d47b8",
    "context-transfer-2026-12-12": "e4114c7bd8b5e2730d8a6067e96f410375fd2e035703c7e4e1ba283c409fa21c",
    "short-evidence-binding-2026-12-12": "253ccd5928925d4900ce973e8ddc3833a9eec66f899b8ed470265879ce0f9f4b",
}
VIEWS = ("full", "task", "history", "dual")
SEEDS = ("data-v3", "long_train")
EXTRA = ("binding_train", "contexts", "coverage")


def prepare():
    refs = []
    for name, sha in LOCKS.items():
        path = EVIDENCE / (name+".json")
        if digest(path) != sha:
            raise ValueError("Historical evidence drift")
        refs.append(json.loads(path.read_text()))
    prior, previous, initial = refs
    data, _ = load()
    data.pop("data-v2")
    if {k: panel_hash(v) for k, v in data.items()} != prior["inputs"]:
        raise ValueError("Previous input drift")
    data.update(binding_train=panel("train"), contexts=examples())
    if (panel_hash(data["contexts"]) != previous["rows_sha256"]["split"] or
            panel_hash(data["binding_train"]) != initial["input_sha256"]["binding_train"]):
        raise ValueError("Training material drift")
    training = [row for k in SEEDS+EXTRA for row in data[k]]
    if any(r["split"] != "train" for r in training):
        raise ValueError("Non-training source")
    check_overlap(training, [row for k in KEYS if k != "coverage" for row in data[k]])
    check_overlap(data["coverage"], [row for k in SEEDS+EXTRA[:-1] for row in data[k]])
    return data, prior["results"]["mean_101"], previous, initial


def messages(row, view):
    if view == "full":
        return row["state"]
    if view not in ("task", "history"):
        raise ValueError("Unknown text view")
    q, h = task_and_evidence(row)
    return [dict(role="user", content=q if view == "task" else h)]


def dual(a, b):
    if a.shape != b.shape:
        raise ValueError("Mismatched features")
    return np.column_stack([a, b])/np.sqrt(2.)


def encode_panel(agent, rows, view, cache):
    from laya.common import serialize_state
    projected = [dict(state=messages(r, view)) for r in rows]
    keys = [serialize_state(r["state"]) for r in projected]
    if view == "full":
        return embed(agent, projected), keys
    missing = {key: row for key, row in zip(keys, projected, strict=True) if key not in cache}
    if missing:
        features = embed(agent, list(missing.values()))
        cache.update(zip(missing, features, strict=True))
    return np.stack([cache[key] for key in keys]), keys


def fit_scores(data, vectors, folds, expanded):
    sources = SEEDS+EXTRA[:-1] if expanded else SEEDS
    fixed = [r for k in sources for r in data[k]]
    if any(r["split"] != "train" for r in fixed+data["coverage"]):
        raise ValueError("Training only")
    outputs = {"coverage": [None]*len(folds)}
    support = {}
    for slot in ((*range(6), None) if expanded else (None,)):
        seen = [i for i, f in enumerate(folds) if slot != f] if expanded else []
        rows = fixed + [data["coverage"][i] for i in seen]
        x = np.concatenate([*(vectors[k] for k in sources), vectors["coverage"][seen]])
        head = fit_readout(x, rows)
        support[str(slot)] = dict(rows=len(rows), requests=len({r["request_id"] for r in rows}),
                                  labels=Counter(r["label"] for r in rows))
        if slot is None:
            for k in KEYS:
                if k != "coverage" or not expanded:
                    outputs[k] = head(vectors[k]).tolist()
        else:
            held = [i for i, f in enumerate(folds) if slot == f]
            for j, s in zip(held, head(vectors["coverage"][held]).tolist(), strict=True):
                outputs["coverage"][j] = s
    return outputs, support


def evaluate(rows, scores, ref, k):
    x = np.asarray(scores)
    if x.shape != (len(rows), 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite aligned three-way scores")
    actions = [LABELS[i] for i in x.argmax(axis=1)]
    grouped = k in ("long", "independent", "direct")
    result = score_predictions(rows, actions, group_by_request=grouped)
    result.update(scores=scores, correct=sum(r["label"] == a for r, a in zip(rows, actions, strict=True)),
                  total=len(rows), vs_prior={j: len(v) for j, v in deltas(ref, result).items()})
    if grouped:
        hits = request_scores(rows, actions)
        result["whole"] = dict(correct=sum(hits.values()), total=len(hits))
    if k == "binding":
        result["matched_histories"] = binding_groups(rows, actions)
    if k == "free":
        result["pairs"] = pair_metrics(rows, actions)["pairs"]
    if k == "independent":
        info = collect(rows, actions)
        result.update(focus=info["focus"], anchors=info["anchors"])
    return result


def verify_mixed(results, previous, initial):
    checked = 0
    for k in ("short", "long", "free"):
        if results[k]["predictions"] != previous["results"]["base"][k]["predictions"]:
            raise ValueError(f"Historical {k} predictions differ")
        checked += results[k]["total"]
    if [(p["id"], p["gold_action"], p["final_action"]) for p in results["binding"]["predictions"]] != [
            (p["id"], p["gold"], p["mixed"]) for p in initial["outcomes"]["binding"]]:
        raise ValueError("Binding predictions differ")
    return checked + results["binding"]["total"]


def support(keys, folds, expanded):
    sources = SEEDS+EXTRA[:-1] if expanded else SEEDS
    training = {s for k in sources for s in keys[k]}
    counts = Counter()
    for k in KEYS:
        for j, state in enumerate(keys[k]):
            repeated = state in training
            if expanded:
                repeated |= any(s == state and (k != "coverage" or folds[j] != f)
                                for s, f in zip(keys["coverage"], folds, strict=True))
            counts[k] += repeated
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir", type=Path)
    output.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["mps", "cpu"], required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), STUDY, Path(__file__).resolve(), args.device)
    if args.output.exists():
        raise ValueError("Use a new output path")
    torch.set_num_threads(2)
    times = {}
    data, ref, previous, initial = timed(times, "prepare", prepare)
    folds = fold_index(data["coverage"])
    hashes = checkpoint_artifact_hashes(MODEL)
    if hashes != previous["model"] or hashes != initial["checkpoint_sha256"]:
        raise ValueError("Checkpoint drift")
    load_questions(MODEL / "schema.json")
    agent = timed(times, "load", load_agent, MODEL, args.device)
    timed(times, "first_batch", embed, agent, data["data-v3"][:BATCH_SIZE])
    embeddings, results, sizes, overlaps = {}, {}, {}, {}
    keys, caches = {}, {}
    for view in VIEWS:
        if view == "dual":
            vectors = {k: dual(embeddings["full"][k], embeddings["task"][k]) for k in data}
            keys[view] = {k: list(zip(keys["full"][k], keys["task"][k], strict=True)) for k in data}
        else:
            cache = {}
            vectors, keys[view] = {}, {}
            for k, rows in data.items():
                vectors[k], keys[view][k] = timed(times, "warm_"+view+"_"+k, encode_panel, agent, rows, view, cache)
            caches[view] = sum(map(len, data.values())) if view == "full" else len(cache)
            embeddings[view] = vectors
        for source in ("mixed", "expanded"):
            tag = view+"_"+source
            expanded = source == "expanded"
            scores, sizes[tag] = timed(times, "fit_"+tag, fit_scores, data, vectors, folds, expanded)
            results[tag] = {k: evaluate(data[k], scores[k], ref[k], k) for k in KEYS}
            if tag == "full_mixed":
                checked = verify_mixed(results[tag], previous, initial)
            overlaps[tag] = support(keys[view], folds, expanded)
    if checkpoint_artifact_hashes(MODEL) != hashes:
        raise ValueError("Checkpoint changed during run")
    write(args.output, dict(scope="R17 fixed Laya, pre-existing train and development only.",
          plan_sha256=digest(PLAN), code_sha256=digest(Path(__file__)), sources=LOCKS, model=hashes,
          device=str(agent.device), readout="CPU float64", batch_size=BATCH_SIZE,
          precision=str(next(agent.model.encoder.parameters()).dtype), ridge=RIDGE_PENALTY, labels=list(LABELS),
          inputs={k:panel_hash(v) for k, v in data.items()}, folds=folds, checked=checked,
          timing_seconds=times, encoded_rows=caches, support=sizes, overlap=overlaps, results=results))
    for k, v in results.items():
        print(k, *(v[p]["correct"] for p in ("short", "free", "binding", "coverage")),
              v["long"]["whole"]["correct"], v["independent"]["whole"]["correct"])


if __name__ == "__main__":
    main()
