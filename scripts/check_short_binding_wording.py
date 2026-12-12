"""Post-hoc paired wording check, holding every learned parameter and rule fixed."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from short_evidence_panel import TOPICS, bigrams, check_overlap, validate_panel
from validate_short_evidence_binding import (
    ARCHIVE, MODEL, ROOT, LABELS, add_features, checkpoint_artifact_hashes, datasets, contrasts, summarize,
    digest, embed, fit_readout, load_agent, paired, panel_hash,
)


def reword(row):
    """Change only the final question span, never the history or selected object."""
    index = int(row["scenario_family_id"].rsplit("-", 1)[1])
    _, _, field, _, alias = TOPICS["validation"][row["domain"]][index]
    old, new = (alias, field + "是什么") if row["paraphrase"] else (field + "是什么", alias)
    last = row["state"][-1]["content"]
    if not last.endswith(old + "？"):
        raise ValueError("Unexpected question suffix")
    state = [*row["state"][:-1], {"role": "user", "content": last.removesuffix(old + "？") + new + "？"}]
    return {**row, "state": state, "paraphrase": not row["paraphrase"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("mps", "cpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence file")
    original = ROOT / "reports/evidence/short-evidence-binding-2026-12-12.json"
    record = json.loads(original.read_text())
    if (checkpoint_artifact_hashes(MODEL) != record["checkpoint_sha256"]
            or digest(ARCHIVE) != record["archive_sha256"]
            or any(digest(ROOT / "scripts" / k) != v for k, v in record["code_sha256"].items())):
        raise ValueError("Experimental inputs changed")
    start = perf_counter()
    agent = load_agent(MODEL, args.device)
    loaded = perf_counter() - start
    data, inputs = datasets(agent, json.loads(ARCHIVE.read_text()))
    if inputs != record["input_sha256"]:
        raise ValueError("Input drift")
    train = data["mixed"] + data["additional"]
    baseline = data["binding"]
    flipped = [reword(r) for r in baseline]
    if [reword(r) for r in flipped] != baseline:
        raise ValueError("Wording intervention was not reversible")
    validate_panel(flipped, "validation")
    check_overlap(train, flipped)
    start = perf_counter()
    embed(agent, train[:record["batch_size"]])
    cold = perf_counter() - start
    start = perf_counter()
    x = np.concatenate([embed(agent, data[s]) for s in ("mixed", "additional")])
    old_x, new_x = embed(agent, baseline), embed(agent, flipped)
    warm = perf_counter() - start
    predict = fit_readout(add_features(x, train, "scoped"), train)

    def classify(features, rows):
        scores = predict(add_features(features, rows, "scoped"))
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite prediction")
        return [LABELS[i] for i in scores.argmax(axis=1)]

    before = classify(old_x, baseline)
    after = classify(new_x, flipped)
    if [(r["id"], r["label"], a) for r, a in zip(baseline, before, strict=True)] != [
            (o["id"], o["gold"], o["scoped"]) for o in record["outcomes"]["binding"]]:
        raise ValueError("Failed to reproduce original predictions")
    outcomes, by_view = [], defaultdict(list)
    error_sources = Counter()
    for r, f, a, b in zip(baseline, flipped, before, after, strict=True):
        exact, paraphrase, direct, alias = (f, r, b, a) if r["paraphrase"] else (r, f, a, b)
        by_view["exact"].append((exact, direct))
        by_view["paraphrase"].append((paraphrase, alias))
        first, _, last = [t["content"] for t in paraphrase["state"]]
        scores = [len(bigrams(s) & bigrams(last)) for s in first.split("。") if s]
        tied = len(scores) == 2 and scores[0] == scores[1]
        if alias != r["label"]:
            error_sources[f"{r['label']}->{alias},tie={tied}"] += 1
        outcomes.append({"id": r["id"], "gold": r["label"], "exact": direct, "paraphrase": alias,
                         "alias_overlap_tied": tied})
    results = {}
    for view, items in by_view.items():
        results[view] = {}
        for note, key in ((False, "clean"), (True, "with_note")):
            rows, actions = zip(*[(r, a) for r, a in items if r["distractor"] == note], strict=True)
            results[view][key] = {**summarize(rows, actions), **contrasts(rows, actions)}
    pairs = {}
    for note in (False, True):
        indexes = [i for i, r in enumerate(baseline) if r["distractor"] == note]
        families = [baseline[i]["scenario_family_id"] for i in indexes]
        hits = [[outcomes[i][key] == outcomes[i]["gold"] for i in indexes] for key in ("exact", "paraphrase")]
        pairs["with_note" if note else "clean"] = paired(families, *hits)
    result = {"scope": "post-hoc synthetic development diagnostic, same 32 families; no parameter or rule changes",
              "source_sha256": digest(original), "script_sha256": digest(Path(__file__)),
              "changed_view_sha256": panel_hash(flipped), "old_scoped_predictions_reproduced": len(before),
              "device": str(agent.device), "encoder_dtype": str(next(agent.model.encoder.parameters()).dtype),
              "readout": "CPU float64", "model_load_seconds": loaded, "cold_first_batch_seconds": cold,
              "resident_train_and_two_view_embedding_seconds": warm,
              "results": results, "paired_exact_to_paraphrase": pairs, "alias_errors": error_sources,
              "outcomes": outcomes}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
