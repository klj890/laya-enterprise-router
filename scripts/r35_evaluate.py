"""Frozen heads evaluated on previously seen development or one locked confirmation."""

from time import perf_counter
from collections import Counter
from datetime import datetime, timezone
import sys
import torch
from r31_coverage import (
    read,
    save,
    sha,
    group,
    require,
    lines,
    EV,
    ROOT,
    LABELS,
    digest,
)
from r32_vectors import encode, flatten, VALID, CACHE, load, CONTROL, model
from r32_public import FILE
from r33_study import features, ARMS, MODELS, restore, predict
from r34_benchmark import w_head, FINAL
from r35_score import score
from r35_transfer import ARMS as SCALES
from enterprise_router.runtime import load_questions, apply_policy
from enterprise_router.long_route import classify_states
from run_context_applicability import states
from weight_language import readout, action


def native(agent, rows):
    qs = load_questions(ROOT / "checkpoints/run-3/schema.json")
    plain = [states(*([r["h"], r["q"]] if r["h"] else [r["q"]]))["state"] for r in rows]
    results = []
    for i in range(0, len(plain), 8):
        xs = plain[i : i + 8]
        res, timing = classify_states(agent, qs, xs, None, 8)
        if timing["truncated_rows"]:
            res = []
            for state in xs:
                v, _ = classify_states(agent, qs, [state], None, 1)
                res.append(v[0] if v else None)
        results.extend(res)
    require(len(results) == len(rows), "native row count")
    policy = read(ROOT / "checkpoints/run-3/policy.json")
    return dict(
        native=[x["model_choice"] if x else "unsupported" for x in results],
        policy=[
            apply_policy(list(x["probabilities"].values()), policy, x["model_choice"])
            if x
            else "unsupported"
            for x in results
        ],
    ), results


def infer(rows, x, extra):
    pred = dict(extra)
    prob = {}
    times = {}
    present = [bool(r["h"]) for r in rows]
    w = w_head()
    start = perf_counter()
    raw = readout(w, x[:, 0], x[:, 1], present)
    actions = [action(r, "W") for r in raw]
    pred["W"] = [a for a, g in actions]
    times["W"] = perf_counter() - start
    for arm in (*ARMS, *SCALES):
        fit = read(MODELS / ("fit.json" if arm in ARMS else "transfer.json"))
        require(sha(CACHE / (arm + ".npz")) == fit["full"][arm]["sha"], arm)
        head = restore(arm)
        start = perf_counter()
        z = features(
            torch.from_numpy(x),
            torch.tensor(present, dtype=torch.float32),
            arm if arm in ARMS else "M0",
        )
        out = predict(head, z)
        pred[arm] = [LABELS[i] for i in out[:, :3].argmax(1).tolist()]
        times[arm] = perf_counter() - start
        prob[arm] = out.tolist()
    pred["M3"] = [
        "clarify" if p[4] >= 0.5 else a
        for a, p in zip(pred["M2"], prob["M2"], strict=True)
    ]
    return dict(
        ids=[r["id"] for r in rows],
        actions=pred,
        scores=prob,
        W_gates=[g for _, g in actions],
        W_raw=raw,
        seconds=times,
        rows_sha=digest(rows),
    )


def analyze(rows, run, panels, ci=False):
    stats = {}
    for name, indices in panels.items():
        ix = list(indices)
        subset = [rows[i] for i in ix]
        pred = {k: [a[i] for i in ix] for k, a in run["actions"].items()}
        stats[name] = {
            k: score(
                subset,
                v,
                pred["W"],
                [run["scores"][k][i] for i in ix] if k in run["scores"] else None,
                ci=ci,
            )
            for k, v in pred.items()
        }
        print(
            name,
            [
                (k, v["correct"], v["requests"]["overall"]["correct"])
                for k, v in stats[name].items()
            ],
            flush=True,
        )
    return stats


def development():
    rows, x = load("dev")
    panels = group(range(len(rows)), lambda i: rows[i]["source"])
    old = read(EV / "context-applicability-2026-12-12/results.json")["panels"]
    prior = read(EV / "semantic-recovery-2026-12-12/results.json")["panels"]
    controls = read(EV / "evidence-gate-2026-12-12/results.json")["results"]["both"]
    # Historical native and R11 consistent across their five shared panels.
    run = infer(rows, x, {})
    for k, ix in panels.items():
        require(
            [run["actions"]["W"][i] for i in ix] == prior[k]["actions"]["W"],
            "W drift " + k,
        )
        if k == "language":
            continue
        require([rows[i]["id"] for i in ix] == old[k]["ids"], "native alignment")
        native_actions = old[k]["actions"]["native"]
        for a, v in dict(
            native=native_actions,
            policy=["retrieve" if t == "skip" else t for t in native_actions],
            R11=[p["final_action"] for p in controls[k]["predictions"]],
        ).items():
            run.setdefault("historical", {}).setdefault(k, {})[a] = v
    stats = analyze(rows, run, panels)
    for k, other in run["historical"].items():
        ix = panels[k]
        for arm, v in other.items():
            stats[k][arm] = score(
                [rows[i] for i in ix], v, [run["actions"]["W"][i] for i in ix]
            )
    if (MODELS / "predictions.json").exists():
        for k, v in read(MODELS / "predictions.json")["actions"].items():
            require(run["actions"][k] == v, "changed baseline " + k)
    save(MODELS / "extended-predictions.json", run)
    save(MODELS / "extended-development.json", stats)


def confirmation():
    lock = read(FINAL / "lock.json")
    require(
        all(sha(ROOT / k) == v for k, v in lock["files"].items()),
        "locked configuration drift",
    )
    require(not (FINAL / "predictions.json").exists(), "already predicted")
    rows = flatten(lines(VALID), "validation")
    public = read(CONTROL / "public.json")
    require(sha(FILE) == public["sha"], "public drift")
    rows += flatten(lines(FILE), "external")
    t = perf_counter()
    agent = model()
    loaded = perf_counter()
    x, meta = encode(agent, rows)
    encoded = perf_counter()
    baseline, raw = native(agent, rows)
    native_end = perf_counter()
    run = infer(rows, x, baseline)
    run.update(
        locked=sha(FINAL / "lock.json"),
        native_decisions=raw,
        encoding=meta,
        recorded_utc=datetime.now(timezone.utc).isoformat(),
        load_s=loaded - t,
        encoding_s=encoded - loaded,
        native_s=native_end - encoded,
    )
    save(FINAL / "predictions.json", run)


def reveal():
    rows = flatten(lines(VALID), "validation") + flatten(lines(FILE), "external")
    run = read(FINAL / "predictions.json")
    require(
        run["locked"] == sha(FINAL / "lock.json") and run["rows_sha"] == digest(rows),
        "drift",
    )
    sizes = Counter(r["request"] for r in rows)
    panels = group(
        range(len(rows)),
        lambda i: ("new_short" if sizes[rows[i]["request"]] == 1 else "new_long")
        if rows[i]["source"] == "validation"
        else rows[i]["domain"],
    )
    stats = analyze(rows, run, panels, ci=True)
    public = read(CONTROL / "public.json")
    ids = {r["request"]: i for i, r in enumerate(rows)}
    for name, meta in public["stats"].items():
        for arm, a in run["actions"].items():
            stats[name][arm]["paired_both"] = [
                sum(
                    all(a[ids[i]] == rows[ids[i]]["action"] for i in edge)
                    for edge in meta["pairs"]
                ),
                len(meta["pairs"]),
            ]
    save(FINAL / "results.json", stats)


if __name__ == "__main__":
    torch.set_num_threads(2)
    {"dev": development, "predict": confirmation, "reveal": reveal}[sys.argv[1]]()
