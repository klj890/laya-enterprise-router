"""Offline, pre-specified comparison of relevance and sufficiency on synthetic conversations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from check_short_binding_wording import reword
from enterprise_router.long_task import plan_request
from short_evidence_panel import QUOTED, TOPICS, check_overlap
from sufficiency_panel import CASES, decision, parse, rows, select_threshold
from validate_cached_semantic_encoder import encoded, load_cached_model
from validate_short_evidence_binding import (
    ARCHIVE, LABELS, MODEL, ROOT, add_features, checkpoint_artifact_hashes, datasets, digest,
    embed, fit_readout, load_agent, paired, panel_hash, summarize,
)

EVIDENCE = ROOT / "reports/evidence"
PREVIOUS = EVIDENCE / "short-evidence-binding-2026-12-12.json"
WORDING = EVIDENCE / "short-binding-wording-2026-12-12.json"
PLAN = ROOT / "docs/plans/2026-12-12-evidence-sufficiency.md"
SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots"
            / "183bb99aa7af74355fb58d16edf8c13ae7c5433e")


def timed(times, name, function, *args):
    start = perf_counter()
    result = function(*args)
    times[name] = perf_counter() - start
    return result


class Semantic:
    """Memoize individual sentence vectors, never labels or full predictions."""

    def __init__(self, path, device):
        self.model, self.tokenizer, self.sha, self.limit = load_cached_model(path, device)
        self.device = device
        self.cache = {}

    def prime(self, texts):
        keys = [(s, None) for s in dict.fromkeys(texts)]
        encoded(self.model, self.tokenizer, keys, self.cache, self.device, self.limit)

    def cosine(self, first, second):
        return float(self.cache[first, None] @ self.cache[second, None])


def training_scores(enc, times):
    queries = []
    for group in TOPICS["train"].values():
        for i, (_, _, field, _, alias) in enumerate(group):
            for question in (field + "是什么", alias):
                queries.append((question, field, group[(i + 1) % len(group)][2]))
    texts = list(dict.fromkeys(s for triple in queries for s in triple))
    timed(times, "text2vec_first_32", enc.prime, texts[:32])
    timed(times, "text2vec_remaining_train", enc.prime, texts[32:])
    scores = [(enc.cosine(q, yes), enc.cosine(q, no)) for q, yes, no in queries]
    return {**select_threshold(*zip(*scores, strict=True)), "scores": scores,
            "queries_sha256": panel_hash(queries)}


def evidence(row, structured):
    first, _, last = row["state"]
    if structured:
        target, query, records = parse(first["content"], last["content"])
        return target, query, {k: pair[0] for k, pair in records.items()}
    query = QUOTED.sub("", last["content"])
    records = {QUOTED.search(s)[1]: QUOTED.sub("", s) for s in first["content"].split("。") if s}
    target = QUOTED.search(last["content"])
    return target[1] if target else None, query, records


def semantic_flags(item, cosine):
    target, query, fields = item
    if target is None:
        return 0, 0, 1
    scores = {k: cosine(query, field) for k, field in fields.items()}
    return (1, 0, 0) if scores.get(target) == max(scores.values()) else (0, 1, 0)


def classify(rows_, vectors, predict, enc, structured, times, key):
    items = [evidence(row, structured) for row in rows_]
    timed(times, f"text2vec_{key}", enc.prime,
          [s for _, query, fields in items for s in (query, *fields.values())])
    flags = [semantic_flags(item, enc.cosine) for item in items]
    choices = {}
    for name, features in (("lexical", add_features(vectors, rows_, "scoped")),
                           ("semantic", np.column_stack((vectors, np.asarray(flags, dtype=np.float32))))):
        scores = predict(features)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite readout")
        choices[name] = [LABELS[i] for i in scores.argmax(axis=1)]
    return choices


def paired_behavior(data, choices):
    keyed = {(r["scenario_family_id"], r["case"], r["reverse"], r["paraphrase"], r["target"]): a
             for r, a in zip(data, choices, strict=True)}
    if len(keyed) != 1920:
        raise ValueError("Missing or duplicate intervention")
    counts = Counter()
    for (family, case, rev, alias, target), action in keyed.items():
        if not rev:
            counts["order_changed"] += action != keyed[family, case, 1, alias, target]
            counts["order_pairs"] += 1
        if not alias:
            counts["wording_changed"] += action != keyed[family, case, rev, 1, target]
            counts["wording_pairs"] += 1
        if case == "a_only" and target != "none":
            other = keyed[family, "b_only", rev, alias, target]
            expected = ("skip", "retrieve") if target == "a" else ("retrieve", "skip")
            counts["swap_both_correct"] += (action, other) == expected
            counts["swap_pairs"] += 1
        if case == "both" and target == "b":
            other = keyed[family, "missing", rev, alias, target]
            counts["withdrawal_both_correct"] += (action, other) == ("skip", "retrieve")
            counts["withdrawal_pairs"] += 1
    return counts


def breakdown(data, actions):
    slices = defaultdict(Counter)
    for r, a in zip(data, actions, strict=True):
        for name in (r["case"], "alias" if r["paraphrase"] else "exact",
                     f"{r['case']}_{r['target']}", f"{r['case']}_{r['target']}_{r['paraphrase']}"):
            slices[name]["total"] += 1
            slices[name]["correct"] += a == r["label"]
            slices[name][r["label"] + "->" + a] += 1
    return dict(summary=summarize(data, actions), behavior=paired_behavior(data, actions), slices=slices)


def combinations(data, short, tokenizer, cosine, threshold):
    # Deterministic layout. One case per family per request; no decision inspects annotations.
    families = sorted({r["scenario_family_id"] for r in data})
    index = {(r["scenario_family_id"], r["case"], r["reverse"], r["paraphrase"], r["target"]): (r, a)
             for r, a in zip(data, short, strict=True)}
    results = {}
    for size in (2, 4, 8):
        records = []
        for n in range(32):
            rows_and_actions = [index[families[(n + j * 5) % 32], CASES[(n + j) % len(CASES)],
                                      (n // 2 + j) % 2, (n + j // 2) % 2, ("a", "b", "none")[(n + j) % 3]]
                                for j in range(size)]
            tasks = [r["state"][0]["content"] + " 问题：" + r["state"][-1]["content"] for r, _ in rows_and_actions]
            content = "\n".join(f"{i}. {s}" for i, s in enumerate(tasks, 1))
            plan = plan_request(content, tokenizer)
            structure = (plan["status"] == "ready_structural_only"
                         and [t["text"] for t in plan["tasks"]] == tasks
                         and all(not t["shared_context"] and not t["dependencies"] for t in plan["tasks"]))
            predictions = ["unsupported"] * size
            if structure:
                predictions = [decision(parse(*t["text"].split(" 问题：")), cosine, threshold) for t in plan["tasks"]]
            gold = [r["label"] for r, _ in rows_and_actions]
            records.append(dict(row_ids=[r["id"] for r, _ in rows_and_actions],
                                structure=structure, tokens=plan["request_tokens"],
                                matched_short=predictions == [a for _, a in rows_and_actions],
                                gold=gold, predicted=predictions, complete=predictions == gold))
        results[size] = {k: sum(r[k] for r in records) for k in ("structure", "matched_short", "complete")}
        results[size].update(total=len(records), records=records)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "mps"))
    parser.add_argument("--semantic-model", type=Path, default=SNAPSHOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("New output path required")
    torch.set_num_threads(2)
    prior = json.loads(PREVIOUS.read_text())
    wording = json.loads(WORDING.read_text())
    hashes = checkpoint_artifact_hashes(MODEL)
    if (not hashes or hashes != prior["checkpoint_sha256"] or digest(PREVIOUS) != wording["source_sha256"]
            or digest(ARCHIVE) != prior["archive_sha256"]
            or any(digest(ROOT / "scripts" / f) != v for f, v in prior["code_sha256"].items())
            or digest(ROOT / "scripts/check_short_binding_wording.py") != wording["script_sha256"]):
        raise ValueError("Historical inputs or code have changed")
    times = {}
    enc = timed(times, "text2vec_load_including_digest", Semantic, args.semantic_model, args.device)
    fit = training_scores(enc, times)
    threshold = fit["threshold"]
    agent = timed(times, "laya_load", load_agent, MODEL, args.device)
    data, inputs = datasets(agent, json.loads(ARCHIVE.read_text()))
    if inputs != prior["input_sha256"]:
        raise ValueError("Frozen data drift")
    train = data["mixed"] + data["additional"]
    timed(times, "laya_first_16", embed, agent, train[:16])
    vectors = np.concatenate([timed(times, "laya_" + k, embed, agent, data[k]) for k in ("mixed", "additional")])
    predict = timed(times, "cpu_ridge_fit", fit_readout, add_features(vectors, train, "scoped"), train)
    old = [r if r["paraphrase"] else reword(r) for r in data["binding"] if r["distractor"]]
    old_x = timed(times, "laya_previous", embed, agent, old)
    replay = classify(old, old_x, predict, enc, False, times, "previous")
    ref = {r["id"]: r["paraphrase"] for r in wording["outcomes"]}
    if len(old) != 192 or replay["lexical"] != [ref[r["id"]] for r in old]:
        raise ValueError("Previous wording decisions not reproduced")
    new = rows()
    check_overlap(train, new + data["short"] + data["binding"])
    check_overlap(data["binding"], new)
    inputs["new_validation"] = panel_hash(new)
    new_x = timed(times, "laya_new", embed, agent, new)
    choices = classify(new, new_x, predict, enc, True, times, "new")
    parsed = [parse(r["state"][0]["content"], r["state"][-1]["content"]) for r in new]
    for name, opts in (("sufficient", {}), ("literal", {"literal": True}), ("no_value_check", {"check_value": False})):
        choices[name] = [decision(p, enc.cosine, threshold, **opts) for p in parsed]
    deltas = {}
    for name, ix in (("all", list(range(len(new)))), ("alias", [i for i, r in enumerate(new) if r["paraphrase"]])):
        deltas[name] = paired([new[i]["scenario_family_id"] for i in ix], *[
            [new[i]["label"] == choices[arm][i] for i in ix] for arm in ("lexical", "sufficient")])
    long = combinations(new, choices["sufficient"], agent.tok, enc.cosine, threshold)
    if checkpoint_artifact_hashes(MODEL) != hashes:
        raise ValueError("Model drift")
    code = ["validate_evidence_sufficiency.py", "sufficiency_panel.py", "validate_cached_semantic_encoder.py",
            "check_short_binding_wording.py", *prior["code_sha256"]]
    result = {
        "scope": "synthetic development, fixed readout and controlled records; offline action predictions only",
        "plan_sha256": digest(PLAN), "input_sha256": inputs, "model": hashes,
        "prior_sha256": digest(PREVIOUS), "wording_sha256": digest(WORDING),
        "code_sha256": {f: digest(ROOT / "scripts" / f) for f in code},
        "planner_sha256": digest(ROOT / "src/enterprise_router/long_task.py"),
        "text2vec_sha256": {f: digest(args.semantic_model / f) for f in
                            ("model.safetensors", "config.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json")},
        "text2vec_revision": args.semantic_model.name, "threshold_selection": fit,
        "device": str(agent.device), "architecture": platform.machine(), "torch": str(torch.__version__),
        "laya_precision": str(next(agent.model.encoder.parameters()).dtype),
        "semantic_precision": str(next(enc.model.parameters()).dtype), "ridge": "CPU float64",
        "timing_seconds": times, "previous": {k: summarize(old, a) for k, a in replay.items()},
        "previous_actions": replay, "n": len(new), "families": len({r["scenario_family_id"] for r in new}),
        "results": {k: breakdown(new, a) for k, a in choices.items()}, "paired": deltas, "long": long,
        "row_order": [r["id"] for r in new], "gold": [r["label"] for r in new], "actions": choices,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=1)
        stream.write("\n")


if __name__ == "__main__":
    main()
