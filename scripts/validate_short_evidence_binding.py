"""Compare frozen Laya readouts on the old short panel and new synthetic contrasts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_research_comparisons import paired
from enterprise_router.runtime import LABELS, checkpoint_artifact_hashes, load_agent, load_questions
from enterprise_router.train import candidate_partitions
from project_long_training import project
from short_evidence_panel import check_overlap, panel, relation, validate_panel
from validate_frozen_encoder import BATCH_SIZE, RIDGE_PENALTY, embed, fit_readout
from validate_lexical_routing import score_predictions

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/evidence/frozen-laya-embedding-development-2026-11-29.json"
PLAN = ROOT / "docs/plans/2026-12-12-short-evidence-binding.md"
MODEL = ROOT / "checkpoints/run-3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def panel_hash(rows):
    return sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def datasets(agent, archive):
    paths = {"short_train": ROOT / "data-v3/train.jsonl", "short_validation": ROOT / "data-v3/validation.jsonl",
             "long_train": ROOT / "data-v3-long/train.jsonl"}
    inputs = {key: digest(path) for key, path in paths.items()}
    if any(value != archive["inputs"][key] for key, value in inputs.items()):
        raise ValueError("Frozen data hash mismatch")
    short = candidate_partitions(ROOT / "data-v3")
    long = [task for line in paths["long_train"].read_text().splitlines()
            for task in project(json.loads(line), "train", agent.tok)]
    mixed = short["train"] + long
    train, validation = panel("train"), panel("validation")
    for split, rows in (("train", train), ("validation", validation)):
        validate_panel(rows, split)
        inputs["binding_" + split] = panel_hash(rows)
    check_overlap(mixed + train, short["validation"] + validation)
    return {"mixed": mixed, "additional": train, "short": short["validation"], "binding": validation}, inputs


def summarize(rows, actions):
    score = score_predictions(rows, actions, group_by_request=False)
    del score["predictions"]
    score["correct"] = sum(r["label"] == a for r, a in zip(rows, actions, strict=True))
    score["total"] = len(rows)
    return score


def contrasts(rows, actions):
    grouped = defaultdict(list)
    switched = defaultdict(list)
    for row, action in zip(rows, actions, strict=True):
        group = row["scenario_family_id"], row["distractor"]
        hit = row["label"] == action
        grouped[group].append(hit)
        if row["label"] != "clarify":
            switched[group, row["state"][-1]["content"]].append(hit)
    if any(len(hits) != 6 for hits in grouped.values()) or any(len(hits) != 2 for hits in switched.values()):
        raise ValueError("Incomplete contrast")
    return {"all_six": [sum(all(hits) for hits in grouped.values()), len(grouped)],
            "both_owners": [sum(all(hits) for hits in switched.values()), len(switched)]}


def diagnostics(rows, actions):
    results = {}
    for name, note, paraphrase in (("clean", False, None), ("with_note", True, None),
                                    ("note_exact", True, False), ("note_paraphrase", True, True)):
        indexes = [i for i, r in enumerate(rows)
                   if r["distractor"] == note and (paraphrase is None or r["paraphrase"] == paraphrase)]
        subset, choices = [rows[i] for i in indexes], [actions[i] for i in indexes]
        results[name] = {**summarize(subset, choices), **contrasts(subset, choices)}
    return results


def add_features(vectors, rows, mode):
    if mode is None:
        return vectors
    extra = [relation(row["state"], scoped=mode == "scoped") for row in rows]
    return np.column_stack((vectors, np.asarray(extra, dtype=np.float32)))


def evaluate(data, vectors, archive):
    results, decisions = {}, {}
    for name, extra, mode in (("mixed", False, None), ("augmented", True, None),
                              ("any_mention", True, "any"), ("scoped", True, "scoped")):
        train = data["mixed"] + (data["additional"] if extra else [])
        x = np.concatenate([vectors["mixed"], vectors["additional"]]) if extra else vectors["mixed"]
        predict = fit_readout(add_features(x, train, mode), train)
        predictions = {}
        for split in ("short", "binding"):
            values = predict(add_features(vectors[split], data[split], mode))
            if not np.isfinite(values).all():
                raise ValueError("Non-finite decision scores")
            predictions[split] = [LABELS[i] for i in values.argmax(axis=1)]
        if name == "mixed":
            previous = archive["results"]["mixed"]["short"]["predictions"]
            old = [(r["id"], r["gold_action"], r["final_action"]) for r in previous]
            new = [(r["id"], r["label"], a) for r, a in zip(data["short"], predictions["short"], strict=True)]
            if new != old:
                raise ValueError("Archived short predictions differ from rerun")
        results[name] = {"train_rows": len(train), "short": summarize(data["short"], predictions["short"]),
                         "binding": diagnostics(data["binding"], predictions["binding"])}
        decisions[name] = predictions
    pairs = {}
    outcomes = {}
    for split in ("short", "binding"):
        rows = data[split]
        outcomes[split] = [{"id": row["id"], "gold": row["label"],
                            **{name: choices[split][i] for name, choices in decisions.items()}}
                           for i, row in enumerate(rows)]
        for note in ([None] if split == "short" else [True, False]):
            indexes = [i for i, row in enumerate(rows) if row.get("distractor") == note]
            families = [rows[i]["scenario_family_id"] for i in indexes]
            hits = [[rows[i]["label"] == decisions[arm][split][i] for i in indexes]
                    for arm in ("augmented", "scoped")]
            pairs[split if note is None else "with_note" if note else "clean"] = paired(families, *hits)
    return results, pairs, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output path")
    archive = json.loads(ARCHIVE.read_text())
    hashes = checkpoint_artifact_hashes(MODEL)
    if not hashes or hashes["model.safetensors"] != archive["checkpoint_sha256"]:
        raise ValueError("Unexpected encoder checkpoint")
    load_questions(MODEL / "schema.json")
    start = perf_counter()
    agent = load_agent(MODEL, args.device)
    loaded = perf_counter() - start
    data, inputs = datasets(agent, archive)
    start = perf_counter()
    embed(agent, data["mixed"][:BATCH_SIZE])
    first = perf_counter() - start
    vectors, warm = {}, {}
    for split, rows in data.items():
        start = perf_counter()
        vectors[split] = embed(agent, rows)
        warm[split] = perf_counter() - start
    start = perf_counter()
    results, pairs, outcomes = evaluate(data, vectors, archive)
    replay = perf_counter() - start
    if checkpoint_artifact_hashes(MODEL) != hashes:
        raise ValueError("Checkpoint changed")
    record = {
        "scope": "AI-authored development only. Raw classifications, no execution, calibration or blind evaluation.",
        "plan_sha256": digest(PLAN), "input_sha256": inputs, "checkpoint_sha256": hashes,
        "archive_sha256": digest(ARCHIVE), "historical_short_actions_identical": True,
        "code_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "validate_short_evidence_binding.py", "short_evidence_panel.py", "validate_frozen_encoder.py",
            "project_long_training.py", "validate_lexical_routing.py", "audit_research_comparisons.py")},
        "device": str(agent.device), "encoder_dtype": str(next(agent.model.encoder.parameters()).dtype),
        "readout": "CPU float64", "torch": str(torch.__version__), "batch_size": BATCH_SIZE,
        "ridge": RIDGE_PENALTY, "actions": LABELS, "model_load_seconds": loaded,
        "cold_first_embedding_batch_seconds": first, "resident_embedding_seconds_by_split": warm,
        "all_cpu_fits_scoring_and_bootstrap_seconds": replay,
        "labels": {key: Counter(r["label"] for r in rows) for key, rows in data.items()},
        "results": results, "paired_augmented_to_scoped": pairs, "outcomes": outcomes,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
