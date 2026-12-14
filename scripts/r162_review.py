"""R162: independent scalar counting, reconstruction of gates and timings."""

from statistics import median
import numpy as np
from r153_inputs import (
    D,
    ARMS,
    MAIN,
    BASE,
    PANELS,
    rows,
    groups,
    verify,
    read,
    write,
    sha,
)
from r146_fit import select
from r152_review import recount
from r160_score import score
from r160_pairs import paired


def times(r, pred):
    trials = read(D / "trials.json")
    ix = [i for i, x in enumerate(r[:896]) if x["timed"]]
    assert len(trials) == 3 and len(ix) == 176
    out = dict(
        load_s=median(x["load_s"] for x in trials),
        first_ms=median(x["first_ms"] for x in trials),
    )
    for k in (BASE, MAIN):
        values = []
        for run in trials:
            e = [a for a in run["events"] if a["k"] == k]
            assert sorted(a["i"] for a in e) == ix
            assert all(a["y"] == pred[k][a["i"]] and not a["diff"] for a in e)
            values.append([a["ms"] for a in e])
        x = np.array(values)
        out[k] = dict(
            n=x.size,
            p50=float(np.median(x)),
            p95=float(np.quantile(x, 0.95)),
            p95_repeats=np.quantile(x, 0.95, axis=1).tolist(),
            rps=float(1000 / x.mean()),
        )
    return out


def review():
    verify()
    result, examples, sensitivity = score()
    assert result == read(D / "metrics.json") and examples == read(D / "examples.json")
    assert sensitivity == read(D / "sensitivity.json") and paired() == read(
        D / "pairs.json"
    )
    r = rows()
    ix = groups(r)
    stats = result["arms"]
    grid = read(D / "grid.json")
    fit = read(D / "fit.json")["selected"]
    with np.load(D / "oof.npz") as o:
        for k in ARMS:
            choice, curve = select(o[k], o["y"], o["origin"])
            assert choice == fit[k] and curve == grid[k]
    with np.load(D / "scores.npz") as bank:
        pred = {k: bank[k].argmax(1) for k in bank.files}
        for k in ARMS:
            assert np.allclose(
                bank[k], bank[k + "-zero"] + [fit[k]["bias"], 0, 0], rtol=0, atol=1e-10
            )
        for k, rec in stats.items():
            z = bank[k]
            for name, ids in ix.items():
                if name not in rec or name == "C":
                    continue
                a = rec[name]
                assert recount(z, r, ids) == (a["cm"], a["min_fp"], a["max_tp"]), (
                    k,
                    name,
                )
            assert rec["new"]["min_fp"] == rec["curve"]["95"]
            if k != "policy":
                check = read(D / "pairs.json")[k]
                assert check["cross"] - check["skip_as_clarify"] == rec["both"]
                assert check["max_hit"]["48"] == rec["new"]["max_tp"]
        assert np.array_equal(
            pred["policy"], np.where(pred["run3"] == 1, 0, pred["run3"])
        )
    timing = times(r, pred)
    a = stats[MAIN]["new"]
    gates = dict(
        primary=result["interval"]["delta"][0][1] < 0,
        recall=a["recall"] >= 0.95,
        fpr=a["fpr"] <= 0.10,
        clarify=a["clarify"] >= 0.90,
        latency=timing[MAIN]["p95"] <= 60,
    )
    for s in PANELS:
        gates[s + "_retained"] = (
            stats[MAIN][s]["accuracy"] - stats[BASE][s]["accuracy"] >= -0.02
        )
    return dict(
        gates=gates,
        passed=all(gates.values()),
        decisions=sum(map(len, pred.values())),
        timing=timing,
        hashes={
            k: sha(D / k)
            for k in (
                "metrics.json",
                "scores.npz",
                "pairs.json",
                "trials.json",
                "fit.json",
                "sensitivity.json",
            )
        },
    )


if __name__ == "__main__":
    import sys

    a = review()
    if sys.argv[1:] == ["--record"]:
        assert not (D / "review.json").exists()
        write(D / "review.json", a)
    assert a == read(D / "review.json")
    print(a["gates"], a["decisions"], a["timing"])
