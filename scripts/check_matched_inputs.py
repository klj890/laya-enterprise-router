"""Post-hoc matched-input control for lexical vs semantic scope and punctuation dependence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata

import numpy as np

from audit_train_signals import signal
from enterprise_router.train import candidate_partitions
from free_dialogue_cases import cases
from short_evidence_panel import bigrams, relation
from sufficiency_panel import rows
from validate_evidence_sufficiency import (
    ARCHIVE, EVIDENCE, LABELS, MODEL, ROOT, SNAPSHOT, Semantic, add_features, checkpoint_artifact_hashes,
    datasets, digest, embed, evidence, fit_readout, load_agent, paired, panel_hash, semantic_flags, summarize, timed,
)

PLAN = ROOT / "docs/plans/2026-12-12-matched-inputs.md"


def mask_punctuation(row):
    last = row["state"][-1]["content"]
    text = "".join(" " if unicodedata.category(t).startswith("P") else t for t in last)
    return {**row, "state": [*row["state"][:-1], {"role": "user", "content": text}]}


def predict(fit, x):
    scores = fit(x)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    return [LABELS[i] for i in scores.argmax(axis=1)]


def exact_lookup(train, data):
    seen = {}
    for r in train:
        k = signal(r, "punctuation")
        seen.setdefault(k, Counter())[r["label"]] += 1
    majority = Counter(r["label"] for r in train)
    keys = [signal(r, "punctuation") for r in data]
    hits = [r["label"] == max(LABELS, key=seen.get(k, majority).__getitem__) for k, r in zip(keys, data, strict=True)]
    return {"training_patterns": seen, "seen_rows": sum(k in seen for k in keys),
            "seen_correct": sum(hit and key in seen for key, hit in zip(keys, hits, strict=True)),
            "correct": sum(hits), "total": len(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), required=True)
    parser.add_argument("--semantic-model", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("New output required")
    base_path = EVIDENCE / "evidence-sufficiency-2026-12-12.json"
    base = json.loads(base_path.read_text())
    free_path = EVIDENCE / "dialogue-shortcuts-2026-12-12.json"
    diagnostic = json.loads(free_path.read_text())
    if (checkpoint_artifact_hashes(MODEL) != base["model"] or
            any(digest(ROOT / "scripts" / k) != v for k, v in base["code_sha256"].items()) or
            any(digest(args.semantic_model / k) != v for k, v in base["text2vec_sha256"].items())):
        raise ValueError("Primary experiment dependency changed")
    times = {}
    agent = timed(times, "laya_load", load_agent, MODEL, args.device)
    enc = timed(times, "text2vec_load_including_digest", Semantic, args.semantic_model, args.device)
    data, inputs = datasets(agent, json.loads(ARCHIVE.read_text()))
    new = rows()
    if {**inputs, "new_validation": panel_hash(new)} != base["input_sha256"]:
        raise ValueError("Data drift")
    timed(times, "laya_first16", embed, agent, data["mixed"][:16])
    vectors = {k: timed(times, "laya_" + k, embed, agent, d) for k, d in
               (("mixed", data["mixed"]), ("additional", data["additional"]), ("structured", new))}
    train = data["mixed"] + data["additional"]
    mixed = fit_readout(vectors["mixed"], data["mixed"])
    scoped = fit_readout(add_features(np.concatenate([vectors["mixed"], vectors["additional"]]), train, "scoped"), train)
    scores, actions, comparisons = {}, {}, {}
    for level in ("field", "sentence"):
        parts = [evidence(r, level == "field") for r in new]
        texts = list(dict.fromkeys(s for _, q, rec in parts for s in (q, *rec.values())))
        if level == "field":
            timed(times, "text2vec_first32", enc.prime, texts[:32])
        timed(times, "remaining_" + level, enc.prime, texts)
        for method in ("lexical", "semantic"):
            if level == "sentence" and method == "lexical":
                flags = [relation(r["state"], scoped=True) for r in new]
            else:
                similarity = enc.cosine if method == "semantic" else lambda x, y: len(bigrams(x) & bigrams(y))
                flags = [semantic_flags(item, similarity) for item in parts]
            values = np.column_stack((vectors["structured"], np.asarray(flags, dtype=np.float32)))
            result = predict(scoped, values)
            if (method, level) in (("lexical", "sentence"), ("semantic", "field")):
                if result != base["actions"][method]:
                    raise ValueError("Did not reproduce primary decisions")
            scores[level, method] = summarize(new, result)
            actions[level, method] = result
        comparisons[level] = paired([r["scenario_family_id"] for r in new],
                                    *[[r["label"] == a for r, a in zip(new, actions[level, m], strict=True)]
                                      for m in ("lexical", "semantic")])
    punctuation = {}
    short_train = candidate_partitions(ROOT / "data-v3")["train"]
    previous = json.loads((EVIDENCE / "short-evidence-binding-2026-12-12.json").read_text())
    for key, panel, old in (("short", data["short"], previous["outcomes"]["short"]),
                            ("free", list(cases()), diagnostic["predictions"])):
        edited = [mask_punctuation(r) for r in panel]
        before = predict(mixed, timed(times, key, embed, agent, panel))
        if [(r["id"], a) for r, a in zip(panel, before, strict=True)] != [(r["id"], r["mixed"]) for r in old]:
            raise ValueError("Previous dialogue predictions changed")
        after = predict(mixed, timed(times, key + "_masked", embed, agent, edited))
        punctuation[key] = {"before": summarize(panel, before), "after": summarize(panel, after),
                            "flips": sum(x != y for x, y in zip(before, after, strict=True)),
                            "modified": sum(x != y for x, y in zip(panel, edited, strict=True)),
                            "lookup": exact_lookup(short_train, panel), "after_actions": after}
    result = {"scope": "post-hoc paired controls, synthetic development only",
              "code_sha256": digest(Path(__file__)), "plan_sha256": digest(PLAN),
              "sufficiency_sha256": digest(base_path), "free_sha256": digest(free_path),
              "scores": {"_".join(k): v for k, v in scores.items()},
              "actions": {"_".join(k): v for k, v in actions.items()},
              "paired": comparisons, "punctuation": punctuation, "timing": times,
              "device": str(agent.device), "precision": str(next(enc.model.parameters()).dtype),
              "laya_precision": str(next(agent.model.encoder.parameters()).dtype), "ridge": "CPU float64"}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
