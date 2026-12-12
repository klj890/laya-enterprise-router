"""Offline test of a clarification union and a background-only specialist."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from audit_dialogue_shortcuts import pair_metrics
from context_relation_training import training_requests
from independent_long_development import project_all
from run_research_record import execute
from validate_context_transfer import examples
from validate_long_source import view
from validate_task_evidence_mask import fit_relevance
from validate_template_transfer import (
    BATCH_SIZE, ROOT, MODEL, SNAPSHOT, RIDGE_PENALTY, EVAL, binding_groups, check_overlap, collect,
    digest, encoded, fit_readout, fold_index, load_cached_model, panel_hash, predict, prepare, query,
    request_scores, score_predictions, timed,
)
from validate_text_baselines import fit_naive_bayes

PLAN = ROOT / "docs/plans/2026-12-12-context-dispatch.md"
PRIOR = ROOT / "reports/evidence/template-transfer-2026-12-12/results.json"
LOCK = "6e7a9aa3c5a03eb9cbe219fc7d479d195153512f87611612a0512524bfbbbd14"
ARMS = ("ridge", "lexical", "union", "ridge_history", "union_history")


def constant_lines(rows):
    if not rows or any(row["split"] != "train" for row in rows):
        raise ValueError("Use long training rows only")
    return set.intersection(*(set(view(r, "clean")[1].splitlines()) for r in rows)) - {""}


def history(row, constant):
    h = view(row, "clean")[1]
    if "projection_components" in row:
        return "\n".join(line for line in h.splitlines() if line not in constant).strip()
    return h.strip()


def training_impact(rows):
    groups = defaultdict(set)
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Cannot fit relevance from evaluation labels")
        groups[row["scenario_family_id"], row["projected_subtask_id"]].add(row["label"])
    return np.asarray([len(groups[r["scenario_family_id"], r["projected_subtask_id"]]) > 1 for r in rows])


def combine(ridge, lexical, relevant, context):
    union = "clarify" if lexical == "clarify" else ridge
    use = relevant and context is not None
    return dict(ridge=ridge, lexical=lexical, union=union, ridge_history=context if use else ridge,
                union_history=context if use else union)


def fit_body(rows, features):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Use train text only")
    head = fit_readout(features, rows)
    lexical = fit_naive_bayes([dict(label=r["label"], state=[dict(role="user", content=query(r))]) for r in rows])
    return head, lexical


def infer(data, vectors, context_actions, gate, folds):
    result = {a: {"coverage": [None] * len(folds)} for a in ARMS}
    use = {}
    for slot in (*range(6), None):
        train = [i for i, f in enumerate(folds) if f != slot]
        rows = [data["coverage"][i] for i in train] + data["long_train"]
        features = np.concatenate((vectors["coverage"][train], vectors["long_train"]))
        head, lexical = fit_body(rows, features)
        for k in (EVAL if slot is None else ("coverage",)):
            if slot is None:
                for a in ARMS:
                    result[a][k] = [None] * len(data[k])
                use[k] = []
            indices = list(range(len(data[k]))) if slot is None else [i for i, f in enumerate(folds) if f == slot]
            values = vectors[k][indices]
            decisions = predict(head, values)
            relevance = gate(values).tolist()
            for i, decision, keep in zip(indices, decisions, relevance, strict=True):
                r = data[k][i]
                word_action = lexical([dict(role="user", content=query(r))])
                background = context_actions[k][i]
                if slot is None:
                    use[k].append(dict(id=r["id"], relevant=keep, background=background,
                                       used=keep and background is not None))
                for name, action in combine(decision, word_action, keep, background).items():
                    result[name][k][i] = action
    return result, use


def assess(data, predictions, use, previous):
    results, checked = {}, 0
    for arm, panels in predictions.items():
        results[arm] = {}
        for k, actions in panels.items():
            rows = data[k]
            if None in actions:
                raise ValueError("Incomplete crossfit")
            grouped = k in ("long", "direct", "independent")
            score = score_predictions(rows, actions, group_by_request=grouped)
            if arm == "ridge":
                if score["predictions"] != previous[k]["predictions"]:
                    raise ValueError(f"Body decisions drifted: {k}")
                checked += len(rows)
            score.update(correct=sum(r["label"] == a for r, a in zip(rows, actions, strict=True)),
                         total=len(rows), predicted=Counter(actions))
            for ref in ("ridge", "union"):
                deltas = Counter()
                for r, old, action in zip(rows, predictions[ref][k], actions, strict=True):
                    g = r["label"]
                    deltas["changed"] += old != action
                    deltas["gained"] += old != g == action
                    deltas["lost"] += old == g != action
                score["vs_" + ref] = deltas
            if grouped:
                hits = request_scores(rows, actions)
                score["whole"] = {"correct": sum(hits.values()), "total": len(hits)}
            if k == "independent":
                x = collect(rows, actions)
                score.update(focus=x["focus"], anchors=x["anchors"])
            if k == "binding":
                score["matched_histories"] = binding_groups(rows, actions)
            if k == "free":
                score["pairs"] = pair_metrics(rows, actions)["pairs"]
            if k == "coverage":
                hits = Counter()
                for row, a in zip(rows, actions, strict=True):
                    hits[row["scenario_family_id"]] += row["label"] == a
                score["family_hits"] = hits
                score["complete_families"] = sum(v == 8 for v in hits.values())
            results[arm][k] = score
    counts = {k: dict(available=sum(r["background"] is not None for r in items), used=sum(r["used"] for r in items))
              for k, items in use.items()}
    for focus in (True, False):
        items = [r for row, r in zip(data["independent"], use["independent"], strict=True) if row["is_focus"] == focus]
        counts["focus" if focus else "anchor"] = dict(total=len(items), used=sum(r["used"] for r in items))
    return results, counts, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output-dir", type=Path)
    group.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), "context-dispatch", Path(__file__).resolve(), args.device)
    if args.output.exists() or digest(PRIOR) != LOCK:
        raise ValueError("Prior drift or output already exists")
    previous = json.loads(PRIOR.read_text())
    times = {}
    torch.set_num_threads(2)
    data, _ = timed(times, "prepare", prepare)
    if {k: panel_hash(v) for k, v in data.items()} != previous["rows_sha256"]:
        raise ValueError("Input scope changed")
    folds = fold_index(data["coverage"])
    context_train = examples()
    tok = AutoTokenizer.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    relation = project_all(training_requests(), tok)
    for training in (context_train, relation):
        check_overlap(training, [r for k in (*EVAL, "coverage", "long_train") for r in data[k]])
    impact = training_impact(relation)
    constant = constant_lines(data["long_train"])
    model, tokenizer, sha, limit = timed(times, "load", load_cached_model, SNAPSHOT, args.device)
    if sha != previous["model_sha256"]:
        raise ValueError("Encoder changed")
    cache = {}
    def encode(strings):
        return encoded(model, tokenizer, [(s, None) for s in strings], cache, args.device, limit)

    timed(times, "first_batch", encode, [query(r) for r in data["coverage"][:BATCH_SIZE]])
    vectors = {k: timed(times, "warm_" + k, encode, [query(r) for r in rows]) for k, rows in data.items()}
    evidence_vectors = timed(times, "warm_evidence_train", encode, [history(r, constant) for r in context_train])
    relation_vectors = timed(times, "warm_relation_train", encode, [query(r) for r in relation])
    gate = timed(times, "fit_relation", fit_relevance, relation_vectors, impact)
    head = timed(times, "fit_evidence", fit_readout, evidence_vectors, context_train)
    contexts = {}
    for k in (*EVAL, "coverage"):
        texts = [history(row, constant) for row in data[k]]
        present = [t for t in texts if t]
        if k == "coverage" and present:
            raise ValueError("Unexpected history in the template crossfit")
        labels = iter(predict(head, timed(times, "warm_history_" + k, encode, present)) if present else [])
        contexts[k] = [next(labels) if t else None for t in texts]
    predictions, use = timed(times, "fit_and_route", infer, data, vectors, contexts, gate, folds)
    results, counts, checked = timed(times, "score", assess, data, predictions, use, previous["results"]["combined_ridge"])
    report = dict(scope="Synthetic development only, no serving changes", code_sha256=digest(Path(__file__)),
                  plan_sha256=digest(PLAN), prior_sha256=LOCK, rows_sha256=previous["rows_sha256"],
                  relation_sha256=panel_hash(relation), context_sha256=panel_hash(context_train),
                  relation_train_total=len(relation), relation_positive=int(impact.sum()), context_rows=len(context_train),
                  ignored_constant_lines=sorted(constant), verified_predictions=checked, model_sha256=sha,
                  device=str(next(model.parameters()).device), precision=str(next(model.parameters()).dtype),
                  readout="CPU float64", batch_size=BATCH_SIZE, ridge=RIDGE_PENALTY,
                  timing_seconds=times, unique_inputs=len(cache), routing_counts=counts, routing=use, results=results)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    for name, scores in results.items():
        print(name, scores["long"]["whole"], scores["independent"]["whole"], scores["independent"]["focus"])


if __name__ == "__main__":
    main()
