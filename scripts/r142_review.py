"""Byte-independent count check, paired diagnostics and latency summaries."""

from collections import Counter
from statistics import median
import numpy as np
from r133_input import D, LABEL, MAIN, evaluation, verify, read, write, sha
from r137_fit import select
from r139_score import score


def times():
    trials = read(D / "trials.json")
    result = {}
    for k in ("R132", MAIN, "run3"):
        runs = [t for t in trials if t["key"] == k]
        assert len(runs) == 3 and all(
            sorted(x["i"] for x in t["rows"]) == list(range(184)) for t in runs
        )
        a = dict(
            load_s=median(t["load_s"] for t in runs),
            first_ms=median(t["first_ms"] for t in runs),
        )
        for name, low, high in (("single", 0, 120), ("history", 120, 184)):
            r = [x for t in runs for x in t["rows"] if low <= x["i"] < high]
            ms = [x["ms"] for x in r]
            a[name] = dict(
                n=len(ms),
                p50=median(ms),
                p95=float(np.quantile(ms, 0.95)),
                rps=1000 / np.mean(ms),
                disagreements=sum(x["diff"] for x in r),
            )
        result[k] = a
    return result


def review():
    verify()
    stats, examples = score()
    assert stats == read(D / "metrics.json") and examples == read(D / "examples.json")
    with np.load(D / "oof.npz") as z:
        bias, grid = select(z["y"], z["scores"])
        fit = read(D / "fit.json")
        assert bias == fit["bias"] and grid == fit["grid"]
    rows = evaluation()
    with np.load(D / "scores.npz") as z:
        n = 0
        for k in z.files:
            a = z[k]
            assert len(a) == (256 if k in ("run3", "policy") else 6952)
            counts = Counter()
            for r, v in zip(rows, a):
                action = max(range(3), key=lambda j: v[j])
                counts[(r["source"], r["y"], LABEL[action])] += 1
            for src in ("single", "history", "v2validation", "r132"):
                if src in stats["arms"][k]:
                    assert [[counts[src, i, j] for j in LABEL] for i in LABEL] == stats[
                        "arms"
                    ][k][src]["cm"]
            n += len(a)
        raw = z["run3"].argmax(1)
        assert np.array_equal(np.where(raw == 1, 0, raw), z["policy"].argmax(1))
        assert np.allclose(z["shift"], z[MAIN] + [bias, 0, 0])
    timing = times()
    a = stats["arms"][MAIN]
    gates = {
        "positive": stats["paired"]["single"]["delta_ci"][0] > 0,
        "latency": timing[MAIN]["single"]["p95"] <= 60,
    }
    for s in ("single", "history"):
        gates[s + "_recall"] = a[s]["recall"] >= 0.95
        gates[s + "_fpr"] = a[s]["fpr"] <= 0.10
        gates[s + "_clarify"] = a[s]["clarify"] >= 0.90
    for s in ("v2validation", "r132"):
        gates[s + "_retained"] = stats["paired"][s]["difference"] >= -0.02
    return dict(
        gates=gates,
        passed=all(gates.values()),
        timing=timing,
        verified_predictions=n,
        digests={
            f: sha(D / f)
            for f in [
                "metrics.json",
                "trials.json",
                "scores.npz",
                "examples.json",
                "oof.npz",
            ]
        },
    )


if __name__ == "__main__":
    import sys

    d = review()
    if sys.argv[1:] == ["--record"]:
        assert not (D / "review.json").exists()
        write(D / "review.json", d)
    assert d == read(D / "review.json")
    print(d["gates"], d["verified_predictions"])
