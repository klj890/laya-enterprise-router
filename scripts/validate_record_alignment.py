"""R19: local evidence alignment, disjoint held families, frozen Text2Vec readouts."""
import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
import torch

from audit_context_record import check, read
from enterprise_router.runtime import LABELS
from replay_context_studies import EVIDENCE, ROOT, digest, write
from run_research_record import execute
from short_evidence_panel import QUOTED, bigrams, check_overlap
from sufficiency_panel import rows as structured_rows
from validate_cached_semantic_encoder import BATCH_SIZE, encoded, load_cached_model, task_and_evidence
from validate_evidence_sufficiency import SNAPSHOT, timed
from validate_frozen_encoder import fit_readout, RIDGE_PENALTY
from validate_missing_arguments import KEYS, fold_index, score_predictions, pair_metrics, collect, binding_groups
from validate_three_way_reopening import prepare, panel_hash, SEEDS, EXTRA

NAME = "record-alignment"
PLAN = ROOT / f"docs/plans/2026-12-12-{NAME}.md"
LOCKS = {
    "three-way-reopening-2026-12-12/results": "346b84f57c63f2f99543121f58a07925513221b97712665d548363b1443dcef9",
    "evidence-sufficiency-2026-12-12": "1f3dd197f48dce334cb55f500d8f1216220e20b08d6909bf71e01b28fb538883",
}
TRAIN = SEEDS + EXTRA
EVAL = (*KEYS, "structured", "binding_train", "contexts")
ARMS = "ABCDEF"


def sentences(row):
    history = [r["content"] for r in row["state"][:-1] if r["role"] == "user"]
    history.append(row.get("projection_components", {}).get("shared", ""))
    return [s for text in history for s in re.split("[。！？\n]", text) if QUOTED.search(s)]


def features(target, names, lexical, semantic):
    check(len(names) == len(lexical) == len(semantic), "Misaligned sentence scores")
    if not names:
        return {a: (0, 0, 0) for a in "CDEF"}
    result = {}
    for arm, scores, choose in (("C", [0]*len(names), max), ("D", lexical, max),
                                ("E", semantic, max), ("F", semantic, min)):
        value = choose(scores)
        chosen = {s for group, score in zip(names, scores, strict=True) if score == value for s in group}
        result[arm] = (int(bool(chosen & target)), int(bool(target) and not chosen & target), int(not target))
    return result


def inputs():
    for name, sha in LOCKS.items():
        check(digest(EVIDENCE/(name+".json")) == sha, "Earlier record changed")
    r17, r2 = [read(EVIDENCE/(name+".json")) for name in LOCKS]
    data = prepare()[0]
    check({k: panel_hash(x) for k, x in data.items()} == r17["inputs"], "R17 data drift")
    check(digest(ROOT/"scripts/sufficiency_panel.py") == r2["code_sha256"]["sufficiency_panel.py"],
          "Structured source changed")
    data["structured"] = structured_rows()
    check([r["id"] for r in data["structured"]] == r2["row_order"] and
          [r["label"] for r in data["structured"]] == r2["gold"], "Structured gold changed")
    check(all(digest(SNAPSHOT/key) == h for key, h in r2["text2vec_sha256"].items()), "Model drift")
    return data, r2["text2vec_sha256"]


def partitions(data):
    domains = sorted({r["domain"] for r in data["binding_train"]})
    check(len(domains) == 4, "Unexpected domain count")
    folds = {"coverage": fold_index(data["coverage"]),
             "binding_train": [domains.index(r["domain"]) for r in data["binding_train"]],
             "contexts": [r["fold"] for r in data["contexts"]]}
    all_train = [(k, i) for k in TRAIN for i in range(len(data[k]))]
    check(len(all_train) == 2814 and all(data[k][i]["split"] == "train" for k, i in all_train), "Non-train input")
    jobs, records = [], {}
    for prefix, keys, slots in (("family", ("binding_train","contexts"), range(4)),
                               ("coverage", ("coverage",), range(6)),
                               ("all", tuple(k for k in EVAL if k not in folds), [None])):
        for slot in slots:
            held = [(k,i) for k in keys for i in range(len(data[k])) if slot is None or folds[k][i] == slot]
            excluded = set(held)
            seen = [key for key in all_train if key not in excluded]
            fit, test = [[data[k][i] for k,i in ids] for ids in (seen, held)]
            check_overlap(fit, test)
            parts = {task_and_evidence(r) for r in fit}
            qs, hs = map(set, zip(*parts))
            check(not any(task_and_evidence(r) in parts for r in test), "Duplicate pair across split")
            name = prefix if slot is None else f"{prefix}-{slot}"
            counts = {}
            for k in keys:
                items = [task_and_evidence(data[p][i]) for p,i in held if p == k]
                counts[k] = dict(total=len(items), question=sum(q in qs for q,h in items),
                                 history=sum(h in hs for q,h in items), empty_history=sum(not h for q,h in items))
            records[name] = dict(train=len(fit), requests=len({r["request_id"] for r in fit}),
                                 labels=Counter(r["label"] for r in fit), held=counts,
                                 fit_ids_sha256=panel_hash([r["id"] for r in fit]),
                                 held_ids_sha256=panel_hash([r["id"] for r in test]))
            jobs.append((name, seen, held))
    for k in EVAL:
        check(sorted(i for _,_,held in jobs for p,i in held if p == k) == list(range(len(data[k]))),
              "Incomplete or duplicated hold-out")
    return jobs, dict(domains=domains, folds=folds, jobs=records)


def encode(data, model, tok, device, limit, times):
    cache = {}
    def vectors(keys):
        return encoded(model, tok, keys, cache, device, limit)
    parts = {k: [task_and_evidence(r) for r in rows] for k, rows in data.items()}
    all_pairs = [p for items in parts.values() for p in items]
    timed(times, "first_batch", vectors, all_pairs[:BATCH_SIZE])
    cache.clear()
    timed(times, "warm_pairs", vectors, all_pairs)
    timed(times, "warm_separate", vectors, [(s,None) for pair in all_pairs for s in pair])
    marked = {k: [sentences(r) for r in rows] for k, rows in data.items()}
    localized = [(QUOTED.sub("", text),None) for k, group in marked.items()
                 for (q,_), ss in zip(parts[k], group, strict=True) if ss for text in [q,*ss]]
    timed(times, "warm_masked", vectors, localized)
    logs, tables = {}, {a: {} for a in ARMS}
    for k, pairs in parts.items():
        logits = np.stack([cache[p] for p in pairs])
        tables["A"][k] = np.stack([np.concatenate([cache[q,None],cache[h,None]]) for q,h in pairs])/np.sqrt(2.)
        tables["B"][k] = logits
        logs[k] = []
        for (q,h), ss in zip(pairs, marked[k], strict=True):
            names = [sorted(set(QUOTED.findall(s))) for s in ss]
            query = set(QUOTED.findall(q))
            lexical = [len(bigrams(q) & bigrams(s)) for s in ss]
            semantic = [float(cache[QUOTED.sub("",q),None] @ cache[QUOTED.sub("",s),None]) for s in ss]
            logs[k].append(dict(target=sorted(query), names=names, lexical=lexical, semantic=semantic,
                                z=features(query,names,lexical,semantic)))
        for arm in "CDEF":
            tables[arm][k] = np.column_stack((logits, [r["z"][arm] for r in logs[k]]))
    return tables, logs, len(cache)


def fit(data, jobs, arrays):
    scores = {k:[None]*len(data[k]) for k in EVAL}
    for _, seen, held in jobs:
        rows = [data[k][i] for k,i in seen]
        check(all(r["split"] == "train" for r in rows), "Non-training row")
        head = fit_readout(np.stack([arrays[k][i] for k,i in seen]), rows)
        values = head(np.stack([arrays[k][i] for k,i in held]))
        check(np.isfinite(values).all(), "Nonfinite score")
        for (k,i), item in zip(held, values.tolist(), strict=True):
            check(scores[k][i] is None, "Refitting a held-out prediction")
            scores[k][i] = item
    return scores


def evaluate(k, rows, scores):
    actions = [LABELS[j] for j in np.argmax(scores, axis=1)]
    grouped = k in ("long","independent","direct")
    x = score_predictions(rows, actions, group_by_request=grouped)
    x.update(total=len(rows), correct=sum(r["label"] == a for r,a in zip(rows,actions,strict=True)), scores=scores)
    if grouped:
        x["whole"] = {m:sum(b[m] for b in x["request_completion"].values()) for m in ("correct","total")}
    if k == "independent":
        detail = collect(rows, actions)
        x.update(focus=detail["focus"], anchors=detail["anchors"])
    if k == "free":
        x["pairs"] = pair_metrics(rows, actions)["pairs"]
    if k in ("binding", "binding_train"):
        x["matched_histories"] = binding_groups(rows, actions)
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output-dir", type=Path)
    group.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("mps","cpu"), required=True)
    args = parser.parse_args()
    if args.output_dir:
        return execute(args.output_dir.resolve(), NAME, Path(__file__).resolve(), args.device)
    check(not args.output.exists(), "Output path in use")
    torch.set_num_threads(2)
    times = {}
    data, hashes = timed(times,"input",inputs)
    jobs, support = timed(times,"splits",partitions,data)
    model,tok,weight,limit = timed(times,"load",load_cached_model,SNAPSHOT,args.device)
    tables,logs,cache = timed(times,"encode_and_align",encode,data,model,tok,args.device,limit,times)
    results = {}
    for arm in ARMS:
        scores = timed(times, "fit_"+arm, fit, data, jobs, tables[arm])
        results[arm] = {k:evaluate(k,data[k],scores[k]) for k in EVAL}
        print(arm, *(results[arm][k]["correct"] for k in EVAL))
    check(all(digest(SNAPSHOT/key) == h for key,h in hashes.items()), "Model changed")
    metadata = {k:[dict(id=r["id"], family=r["scenario_family_id"], request=r["request_id"], gold=r["label"],
                        query=panel_hash(task_and_evidence(r)[0]), history=panel_hash(task_and_evidence(r)[1]),
                        **{j:r[j] for j in ("case","domain","source","reverse","target","paraphrase","distractor")
                           if j in r}) for r in rows] for k,rows in data.items()}
    write(args.output, dict(scope="Synthetic development, family out-of-fold and fixed validation. No inference service.",
          code_sha256=digest(Path(__file__)), plan_sha256=digest(PLAN), sources=LOCKS, model_sha256=hashes,
          inputs={k:panel_hash(rows) for k,rows in data.items()}, device=str(next(model.parameters()).device),
          precision=str(next(model.parameters()).dtype), readout="CPU float64", ridge=RIDGE_PENALTY,
          labels=list(LABELS), batch_size=BATCH_SIZE, max_tokens=limit, unique_encodings=cache,
          timing_seconds=times, support=support, metadata=metadata, alignment=logs, results=results))


if __name__ == "__main__":
    main()
