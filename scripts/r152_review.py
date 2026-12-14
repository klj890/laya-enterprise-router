"""Validate scores and reproduce the main endpoint with independent scalar counts."""

from collections import Counter
from statistics import median
import numpy as np
from r143_data import (
    D,
    ARMS,
    BASE,
    MAIN,
    LABEL,
    PANELS,
    verify,
    read,
    write,
    dev,
    buckets,
    sha,
)
from r146_fit import select
from r150_score import score
from r150_tail import tail


def timing(pred):
    trials = read(D / "trials.json")
    assert len(trials) == 3
    out = dict(
        load_s=median(r["load_s"] for r in trials),
        first_ms=median(r["first_ms"] for r in trials),
    )
    for k in (BASE, MAIN):
        out[k] = {}
        for name, lo, hi in (("single", 0, 144), ("history", 144, 192)):
            by_rep = []
            for t in trials:
                events = [a for a in t["events"] if a["k"] == k and lo <= a["i"] < hi]
                assert sorted(x["i"] for x in events) == list(range(lo, hi))
                assert all(x["y"] == pred[k][x["i"]] and not x["diff"] for x in events)
                by_rep.append([a["ms"] for a in events])
            ms = np.asarray(by_rep)
            out[k][name] = dict(
                n=ms.size,
                p50=float(np.median(ms)),
                p95=float(np.quantile(ms, 0.95)),
                per_rep=np.quantile(ms, 0.95, axis=1).tolist(),
                rps=1000 / ms.mean(),
            )
    return out


def recount(z, rows, ix):
    cm = Counter()
    pos = []
    neg = []
    for i in ix:
        v = z[i]
        truth = rows[i]["y"]
        action = LABEL[max(range(3), key=lambda j: v[j])]
        cm[truth, action] += 1
        (pos if truth == "R" else neg).append(float(v[0] - max(v[1:])))
    # Walk complete tie blocks; never stop within a block.
    counts = Counter(pos)
    negatives = Counter(neg)
    a = b = 0
    low = len(neg)
    high = 0
    for value in sorted(counts.keys() | negatives.keys(), reverse=True):
        a += counts[value]
        b += negatives[value]
        if a * 100 >= len(pos) * 95:
            low = min(low, b)
        if b * 10 <= len(neg):
            high = max(high, a)
    return [[cm[i, j] for j in LABEL] for i in LABEL], low, high


def review():
    verify()
    res, examples = score()
    assert res == read(D / "metrics.json") and examples == read(D / "examples.json")
    assert tail() == read(D / "tail.json")
    rows = dev()
    ix = buckets(rows)
    stats = res["arms"]
    sel = read(D / "fit.json")["selected"]
    grids = read(D / "grid.json")
    with np.load(D / "oof.npz") as f:
        for k in ARMS:
            choice, grid = select(f[k], f["y"], f["origin"])
            assert choice == sel[k] and grid == grids[k]
    with np.load(D / "scores.npz") as f:
        pred = {k: f[k].argmax(1) for k in f.files}
        for k in ARMS:
            assert np.allclose(
                f[k], f[k + "-zero"] + [sel[k]["bias"], 0, 0], atol=1e-10, rtol=0
            )
        for k, a in stats.items():
            z = f[k]
            for s in (*PANELS, "Clay", "Reed"):
                if s in a:
                    m = a[s]
                    assert recount(z, rows, ix[s]) == (
                        m["cm"],
                        m["min_fp"],
                        m["max_tp"],
                    ), (k, s)
        assert np.array_equal(
            pred["policy"], np.where(pred["run3"] == 1, 0, pred["run3"])
        )
        assert np.array_equal(pred["no_history"][:144], pred[MAIN][:144])
        assert np.array_equal(pred["no_history"][144::2], pred["no_history"][145::2])
    t = timing(pred)
    gates = dict(
        primary=res["interval"]["single"]["delta"][0][1] < 0,
        latency=t[MAIN]["single"]["p95"] <= 60,
    )
    for s in ("single", "history"):
        a = stats[MAIN][s]
        gates[s + "_recall"] = a["recall"] >= 0.95
        gates[s + "_fpr"] = a["fpr"] <= 0.1
        gates[s + "_clarify"] = a["clarify"] >= 0.9
    for s in PANELS[2:]:
        gates[s + "_retained"] = (
            stats[MAIN][s]["accuracy"] - stats[BASE][s]["accuracy"] >= -0.02
        )
    return dict(
        gates=gates,
        passed=all(gates.values()),
        decisions=sum(len(v) for v in pred.values()),
        timing=t,
        hashes={
            n: sha(D / n)
            for n in (
                "trials.json",
                "metrics.json",
                "scores.npz",
                "fit.json",
                "tail.json",
            )
        },
    )


if __name__ == "__main__":
    import sys

    result = review()
    if sys.argv[1:] == ["--record"]:
        assert not (D / "review.json").exists()
        write(D / "review.json", result)
    assert result == read(D / "review.json")
    print(result["gates"], result["decisions"], result["timing"])
