"""One prespecified comparison, separate descriptive panels and interventions."""

from statistics import median
import math
import numpy as np
from r123_panel import (
    AUTH,
    DOM,
    D,
    BASE,
    MAIN,
    SEEDS,
    TAGS,
    GROUPS,
    read,
    write,
    get,
    sha,
)
from r120_score import decode


def endpoints(hit):
    pairs = np.stack([hit[:, i] & hit[:, j] for i, j in [(0, 1), (2, 3)]], 1)
    return pairs.mean(1)


def stats(delta):
    rng = np.random.default_rng(13012)
    ids = rng.integers(0, 9, (10000, 24, 9)) + np.arange(24)[None, :, None] * 9
    draws = delta[ids].mean((1, 2))
    exceed = 1
    for i in range(0, 99999, 2500):
        signs = 2 * rng.integers(0, 2, (min(2500, 99999 - i), 216)) - 1
        exceed += int((np.abs(signs @ delta) >= abs(delta.sum()) - 1e-10).sum())
    sd = float(delta.std(ddof=1))
    return dict(
        delta=float(delta.mean()),
        ci=np.percentile(draws, [2.5, 97.5]).tolist(),
        p=exceed / 100000,
        win=int((delta > 0).sum()),
        loss=int((delta < 0).sum()),
        tie=int((delta == 0).sum()),
        sd=sd,
        n5=math.ceil((2.802 * sd / 0.05) ** 2),
    )


def summaries(rows, pred, exclude):
    gold = np.array([r["y"] for r in rows])
    right = pred == gold
    a = right[:6912].reshape(216, 32)
    f = endpoints(a)
    z = pred[:6912]
    y = gold[:6912]
    assert len(right) == 15744
    outcomes = {}
    for name, start, n, w in [("multi", 7776, 216, 8), ("old8", 14400, 96, 8)]:
        part = rows[start : start + n * w]
        groups = {}
        for r, v in zip(part, right[start : start + n * w], strict=True):
            groups.setdefault(r["family"], []).append(v)
        assert len(groups) == n and all(len(b) == 8 for b in groups.values())
        outcomes[name] = [
            int(sum(sum(v) for v in groups.values())),
            sum(all(v) for v in groups.values()),
        ]
    old = right[15168:].reshape(144, 4)
    by = {}
    for field in ("domain", "author", "similarity"):
        subgroups = {}
        for i, r in enumerate(rows[:6912:32]):
            g = (
                r[field]
                if field != "similarity"
                else ["one_char", "same_type", "far"][i % 9 // 3]
            )
            subgroups.setdefault(g, []).append(i)
        by[field] = {
            k: [len(ix), float(f[ix].mean()), float(a[ix].mean())]
            for k, ix in subgroups.items()
        }
    return dict(
        main=float(f.mean()),
        family=f.tolist(),
        omitted=float(f[~exclude].mean()),
        hit=int(a.sum()),
        three=int(
            sum(v == w or (v in "DT" and w in "DT") for v, w in zip(z, y, strict=True))
        ),
        tool=int(((y != "T") & (z == "T")).sum()),
        cm=[[int(((y == v) & (z == w)).sum()) for w in "RDTC"] for v in "RDTC"],
        groups={j: int(a[:, ix].all(1).sum()) for j, ix in GROUPS.items()},
        state=dict(zip(TAGS, a.sum(0).tolist(), strict=True)),
        cross=float(endpoints(right[6912:7776].reshape(216, 4)).mean()),
        r122=int(right[9504:13680].sum()),
        r112=int(right[13680:14400].sum()),
        natural=[int(old[:, :2].all(1).sum()), int(old[:, 2:].all(1).sum())],
        strata=by,
        **outcomes,
    )


def times(pred, rows):
    trials = read(D / "timing.json")["trials"]
    assert len(trials) == 9
    out = {}
    for k in ["R92", BASE, MAIN]:
        ts = [t for t in trials if t["arm"] == k]
        ref = {r["id"]: v for r, v in zip(rows[:6912], pred[k][:6912], strict=True)}
        for j in range(7776, 9504, 8):
            ref[rows[j]["family"]] = "".join(pred[k][j : j + 8])
        full = [x for t in ts for x in t["hot"]]
        v = dict(
            load=median(t["load"] for t in ts),
            first=median(t["first"]["ms"] for t in ts),
            changes=[
                x["id"] for x in full if x["source"] != "old" and ref[x["id"]] != x["y"]
            ],
            **{
                j: max(t[j] for t in ts) / 2**20
                for j in ["allocated", "driver", "peak_rss_process"]
            },
        )
        for source, n, count in [
            ("single", 1, 216),
            ("new", 8, 48),
            ("old", 2, 16),
            ("old", 4, 16),
            ("old", 8, 16),
        ]:

            def choose(z):
                return [x for x in z if x["source"] == source and x["n"] == n]

            a = choose(full)
            assert len(a) == 3 * count and all(x["calls"] == 1 for x in a)
            ms = [x["ms"] for x in a]
            v[source + str(n)] = dict(
                n=len(a),
                ms=np.percentile(ms, [50, 95, 99]).tolist(),
                rps=1000 / float(np.mean(ms)),
                rep95=[
                    float(np.percentile([x["ms"] for x in choose(t["hot"])], 95))
                    for t in ts
                ],
                **{
                    h: float(np.mean([x[h] for x in a]))
                    for h in ["plan", "encode", "cpu", "tokens", "calls"]
                },
            )
        out[k] = v
    return out


def calculate():
    meta = read(D / "infer.json")
    assert (
        meta["outputs"] == sha(D / "scores.npz")
        and meta["oracle"] == sha(D / "diagnostics.npz")
        and meta["lock"] == sha(D / "lock.json")
    )
    rows = get(D / "panel.gz")
    assert [(r["author"], r["domain"]) for r in rows[:6912:32]] == [
        (a, d) for a in AUTH for d in DOM for _ in range(9)
    ]
    review = read(D / "review.json")
    skip = {
        x.split("/")[0]
        for x in review["boundary"] + [v[0] for v in review["conflicts"]]
    }
    mask = np.array([v["family"] in skip for v in rows[:6912:32]])
    with np.load(D / "scores.npz", allow_pickle=False) as z:
        pred = {k: decode(z[k]) for k in z.files}
    scores = {k: summaries(rows, v, mask) for k, v in pred.items()}
    target = np.array([r["y"] for i, r in enumerate(rows[:6912]) if i % 32 < 8])
    oracle = {}
    with np.load(D / "diagnostics.npz", allow_pickle=False) as z:
        for name in z.files:
            a = (decode(z[name]) == target).reshape(216, 8)
            oracle[name] = dict(
                main=float(endpoints(a).mean()),
                groups={
                    j: int(a[:, ix].all(1).sum())
                    for j, ix in GROUPS.items()
                    if max(ix) < 8
                },
            )
    b = scores[BASE]
    m = scores[MAIN]
    test = stats(np.array(m["family"]) - b["family"])
    return (
        rows,
        pred,
        dict(
            scores=scores,
            omitted=sorted(skip),
            stats=test,
            oracle=oracle,
            lock=meta["lock"],
        ),
    )


def main():
    rows, pred, res = calculate()
    t = times(pred, rows)
    scores = res["scores"]
    b, m = scores[BASE], scores[MAIN]
    delta = res["stats"]
    guard = dict(
        primary=delta["delta"] >= 0.05 and delta["p"] < 0.05,
        seed=all(scores[f"joint-pair-{s}"]["main"] > b["main"] for s in SEEDS),
        withdraw=m["groups"]["withdraw"] >= b["groups"]["withdraw"],
        restore=m["groups"]["restore"] >= b["groups"]["restore"],
        field=all(m["groups"][j] >= b["groups"][j] for j in ("field", "recover_field")),
        new=m["hit"] >= b["hit"] - 6912 * 0.02,
        old=m["r122"] >= b["r122"] - 4176 * 0.02,
        items=m["old8"][0] >= b["old8"][0] - 0.02 * 768,
        old_whole=m["old8"][1] >= b["old8"][1],
        new_whole=m["multi"][1] >= b["multi"][1],
        tools=m["tool"] <= b["tool"] + 0.02 * 6480,
        time=t[MAIN]["single1"]["ms"][1] <= 1.2 * t[BASE]["single1"]["ms"][1],
    )
    write(D / "paired.json", dict(**res, guard=guard, passed=all(guard.values())))
    write(D / "latency.json", t)


if __name__ == "__main__":
    main()
