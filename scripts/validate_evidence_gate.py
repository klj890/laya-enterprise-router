"""Keep both action experts frozen and vary only evidence selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import validate_crossed_evidence_relevance as crossed
from audit_long_studies import deltas
from run_research_record import execute
from validate_context_dispatch import (
    ROOT, MODEL, EVAL, SNAPSHOT, BATCH_SIZE, RIDGE_PENALTY, check_overlap, constant_lines, history,
    training_impact, training_requests, project_all, prepare, panel_hash, encoded, timed, digest,
    load_cached_model, query, score_predictions, collect, binding_groups, pair_metrics, request_scores,
)
from validate_task_evidence_mask import fit_relevance_scores

PLAN = ROOT / "docs/plans/2026-12-12-evidence-gate.md"
PRIOR = ROOT / "reports/evidence/context-dispatch-2026-12-12/results.json"
ARCHIVE = ROOT / "reports/evidence/crossed-evidence-relevance-development-2026-11-29.json"
LOCK = "9a56b83d1fbf8352a47af440bb94956877dfdc9c4656481418a7df7b1837df79"


def cut(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != len(labels) or not np.isfinite(scores).all() or set(labels) != {False, True}:
        raise ValueError("Expected aligned training pairs in both classes")
    distinct = np.unique(scores)
    choices = [distinct[0], *((distinct[:-1] + distinct[1:]) / 2), np.nextafter(distinct[-1], np.inf)]
    best, threshold = max((int(((scores >= t) == labels).sum()), float(t)) for t in choices)
    return dict(threshold=threshold, correct=best, total=len(scores))


def material():
    if digest(PRIOR) != LOCK:
        raise ValueError("Previous evidence changed")
    prior = json.loads(PRIOR.read_text())
    data, _ = prepare()
    if {k: panel_hash(v) for k, v in data.items()} != prior["rows_sha256"]:
        raise ValueError("Input drift")
    tokenizer = AutoTokenizer.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    relation = project_all(training_requests(), tokenizer)
    if panel_hash(relation) != prior["relation_sha256"]:
        raise ValueError("Relation training drift")
    check_overlap(relation, [row for k in EVAL for row in data[k]])
    audit = json.loads(ARCHIVE.read_text())
    train = crossed.crossed(crossed.TRAIN_FAMILIES)
    dev = crossed.crossed(crossed.FAMILIES)
    for name, groups in (("crossed_training", train), ("crossed_development", dev),
                         ("multipassage_development", crossed.MULTI_PASSAGE)):
        if crossed.digest(groups) != audit[name]["sha256"]:
            raise ValueError(f"Old relation material changed: {name}")
    train_pairs, dev_pairs, multi = crossed.pairs(train), crossed.pairs(dev), crossed.multipassage_pairs()
    for col in (0, 1):
        if {crossed.normalized(r[col]) for r in train_pairs} & {crossed.normalized(r[col]) for r in dev_pairs + multi}:
            raise ValueError("Crossed panel overlap")
    constant = constant_lines(data["long_train"])
    if sorted(constant) != prior["ignored_constant_lines"]:
        raise ValueError("Constant-line normalization drift")
    def parts(rows):
        return [(query(r), history(r, constant)) for r in rows]
    inputs = dict(relation=parts(relation), crossed_train=train_pairs, crossed_dev=dev_pairs, multi=multi)
    inputs.update({k: parts(data[k]) for k in EVAL})
    return data, prior, inputs, training_impact(relation)


def vectors(encode, parts):
    q = encode([(task, None) for task, _ in parts])
    h = encode([(background, None) for _, background in parts])
    return dict(task=q, background=h, joint=encode(parts), cosine=np.sum(q * h, axis=1, dtype=np.float64))


def fit(relation, supplement, impact):
    labels = np.tile([True, False], len(supplement["joint"]) // 2)
    heads = {k: fit_relevance_scores(relation[k], impact) for k in ("task", "background", "joint")}
    expanded = fit_relevance_scores(np.concatenate([relation["joint"], supplement["joint"]]),
                                    np.concatenate([impact, labels]))
    thresholds = {"crossed": cut(supplement["cosine"], labels), "relation": cut(relation["cosine"], impact)}

    def score(x):
        scores = {k: head(x[k]) for k, head in heads.items()}
        scores["expanded"] = expanded(x["joint"])
        scores["both"] = np.minimum(scores["task"], scores["expanded"])
        for key, info in thresholds.items():
            scores["cos_" + key] = x["cosine"] - info["threshold"]
        scores["task_cos"] = np.minimum(scores["task"], scores["cos_crossed"])
        return scores
    return score, thresholds


def route(base, prior_route, keep):
    if [r["id"] for r in base] != [r["id"] for r in prior_route]:
        raise ValueError("Action and history row alignment changed")
    used = [bool(k and r["background"] is not None) for k, r in zip(keep, prior_route, strict=True)]
    actions = [r["background"] if take else b["final_action"]
               for r, b, take in zip(prior_route, base, used, strict=True)]
    return used, actions


def evaluate(data, prior, scores):
    outputs, checked = {}, 0
    for k in EVAL:
        rows = data[k]
        original = prior["results"]["ridge"][k]
        old = prior["results"]["ridge_history"][k]
        routing = prior["routing"][k]
        for name, values in {"body": np.full(len(rows), -1.), **scores[k]}.items():
            used, actions = route(original["predictions"], routing, values >= 0)
            result = score_predictions(rows, actions, group_by_request=k in ("independent", "direct", "long"))
            result.update(correct=sum(p["gold_action"] == p["final_action"] for p in result["predictions"]),
                          total=len(rows), used=sum(used), use_mask=used, gate_margins=values.tolist())
            if name in ("body", "task"):
                expected = original if name == "body" else old
                if result["predictions"] != expected["predictions"] or (
                        name == "task" and used != [r["used"] for r in routing]):
                    raise ValueError(f"Prior replay failed for {k} {name}")
                checked += len(rows)
            if "request_completion" in result:
                hits = request_scores(rows, actions)
                result["whole"] = dict(correct=sum(hits.values()), total=len(hits))
            if k == "independent":
                info = collect(rows, actions)
                result.update(focus=info["focus"], anchors=info["anchors"])
                for field, flag in (("focus", True), ("anchors", False)):
                    subset = [(i, row) for i, row in enumerate(rows) if row["is_focus"] == flag]
                    result[field]["used"] = sum(used[i] for i, _ in subset)
                    result[field]["lost_from_body"] = sum(original["predictions"][i]["final_action"] == r["label"]
                                                            and actions[i] != r["label"] for i, r in subset)
            if k == "free":
                result["pairs"] = pair_metrics(rows, actions)["pairs"]
            if k == "binding":
                result["matched_histories"] = binding_groups(rows, actions)
            result["vs_task"] = {key: len(v) for key, v in deltas(old, result).items()}
            outputs.setdefault(name, {})[k] = result
    return outputs, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output-dir", type=Path)
    group.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), "evidence-gate", Path(__file__).resolve(), args.device)
    if args.output.exists():
        parser.error("Use a new path")
    torch.set_num_threads(2)
    times = {}
    data, prior, inputs, impact = timed(times, "prepare", material)
    model, tok, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    if sha != prior["model_sha256"]:
        raise ValueError("Encoder changed")
    cache = {}
    def encode(keys):
        return encoded(model, tok, keys, cache, args.device, limit)
    timed(times, "first_batch", encode, inputs["relation"][:BATCH_SIZE])
    x = {k: timed(times, "warm_" + k, vectors, encode, pairs) for k, pairs in inputs.items()}
    score, thresholds = timed(times, "fit", fit, x["relation"], x["crossed_train"], impact)
    scores = {k: timed(times, "score_" + k, score, v) for k, v in x.items() if k not in ("relation", "crossed_train")}
    results, checked = timed(times, "evaluate", evaluate, data, prior, scores)
    probes = {}
    for name, margins in scores["crossed_dev"].items():
        multi = scores["multi"][name]
        probes[name] = dict(crossed=crossed.pair_metrics(margins, threshold=0),
                            multi=crossed.multi_metrics(multi, threshold=0),
                            pair_scores=margins.tolist(), multi_scores=multi.tolist())
    report = dict(scope="Existing synthetic development panels. Action experts held fixed.",
                  code_sha256=digest(Path(__file__)), plan_sha256=digest(PLAN), prior_sha256=LOCK,
                  archive_sha256=digest(ARCHIVE), input_sha256={k: panel_hash(v) for k, v in inputs.items()},
                  verified_predictions=checked, device=str(next(model.parameters()).device),
                  precision=str(next(model.parameters()).dtype), model_sha256=sha, batch_size=BATCH_SIZE,
                  readout="CPU float64", ridge=RIDGE_PENALTY, timing_seconds=times, unique_inputs=len(cache),
                  cosine_training=thresholds, results=results, probes=probes)
    with args.output.open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    for name, by_panel in results.items():
        i = by_panel["independent"]
        print(name, i["whole"]["correct"], i["focus"]["all_three_correct"], i["anchors"]["used"])


if __name__ == "__main__":
    main()
