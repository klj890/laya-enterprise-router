"""Post-hoc, label-preserving format interventions on two observed development panels."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_dialogue_shortcuts import FROZEN, PLAN, cases, pair_metrics, timed, view
from enterprise_router.train import candidate_partitions
from validate_short_evidence_binding import (
    ROOT, ARCHIVE, MODEL, LABELS, datasets, digest, load_agent, checkpoint_artifact_hashes,
    panel_hash, embed, fit_readout,
)
from validate_text_baselines import fit_naive_bayes

FREE = ROOT / "reports/evidence/dialogue-shortcuts-2026-12-12.json"
PREVIOUS = ROOT / "reports/evidence/short-evidence-binding-2026-12-12.json"


def transform(row, mode):
    state = row["state"]
    if mode == "period":
        last = state[-1]["content"]
        if last[-1] in "。？！.?!":
            last = last[:-1] + "。"
        new = [*state[:-1], {**state[-1], "content": last}]
    else:
        if [t["role"] for t in state] != ["user", "user"]:
            raise ValueError("Expected consecutive user turns")
        if mode == "merged":
            new = [{"role": "user", "content": "\n".join(t["content"] for t in state)}]
        elif mode == "ack":
            new = [state[0], {"role": "assistant", "content": "收到。"}, state[1]]
        else:
            raise ValueError("Unknown intervention")
    return {**row, "state": new}


def score(data, actions, reference):
    return {"correct": sum(r["label"] == p for r, p in zip(data, actions, strict=True)),
            "flips": sum(a != b for a, b in zip(actions, reference, strict=True)),
            "choices": Counter(actions), "actions": actions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("mps", "cpu"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("New output path required")
    first = json.loads(FREE.read_text())
    previous = json.loads(PREVIOUS.read_text())
    if (digest(ROOT / "scripts/free_dialogue_cases.py") != FROZEN or checkpoint_artifact_hashes(MODEL) != first["model"]
            or digest(PREVIOUS) != first["previous_sha256"] or digest(ARCHIVE) != previous["archive_sha256"]):
        raise ValueError("Previous inputs changed")
    times = {}
    agent = timed(times, "load", load_agent, MODEL, args.device)
    data, inputs = datasets(agent, json.loads(ARCHIVE.read_text()))
    if inputs != first["inputs"]:
        raise ValueError("Dataset drift")
    timed(times, "first_batch", embed, agent, data["mixed"][:16])
    vectors = timed(times, "mixed_train", embed, agent, data["mixed"])
    predict = fit_readout(vectors, data["mixed"])
    train = candidate_partitions(ROOT / "data-v3")["train"]
    probe = fit_naive_bayes([{"label": r["label"], "state": view(r, "surface")} for r in train])
    results = {}
    for panel, rows, reference in (("short", data["short"], previous["outcomes"]["short"]),
                                   ("free", list(cases()), first["predictions"])):
        expected = [(r["id"], r["mixed"]) for r in reference]
        results[panel] = {}
        modes = ("original", "period") if panel == "short" else ("original", "period", "merged", "ack")
        base, base_probe = [], []
        for mode in modes:
            current = rows if mode == "original" else [transform(r, mode) for r in rows]
            scores = predict(timed(times, f"{panel}_{mode}", embed, agent, current))
            actions = [LABELS[i] for i in scores.argmax(axis=1)]
            surface = [probe(view(r, "surface")) for r in current]
            if mode == "original":
                if [(r["id"], a) for r, a in zip(rows, actions, strict=True)] != expected:
                    raise ValueError("Prior decisions did not reproduce")
                base, base_probe = actions, surface
            result = dict(changed=sum(r["state"] != t["state"] for r, t in zip(rows, current, strict=True)),
                          sha256=panel_hash(current), mixed=score(rows, actions, base),
                          surface=score(rows, surface, base_probe))
            if panel == "free":
                result["pairs"] = pair_metrics(rows, actions)["pairs"]
            results[panel][mode] = result
    with args.output.open("x", encoding="utf-8") as f:
        json.dump({"scope": "post-hoc format sensitivity only", "results": results,
                   "first_sha256": digest(FREE), "addendum_sha256": digest(PLAN.with_name("2026-12-12-dialogue-sensitivity.md")),
                   "code_sha256": digest(Path(__file__)), "device": str(agent.device),
                   "precision": str(next(agent.model.encoder.parameters()).dtype), "ridge": "CPU float64",
                   "seconds": times}, f, allow_nan=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
