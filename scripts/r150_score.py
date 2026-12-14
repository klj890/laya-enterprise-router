"""Fixed comparisons, high-recall boundary and family-paired uncertainty."""

from collections import defaultdict, Counter
import numpy as np
from r143_data import (
    D,
    MAIN,
    BASE,
    ARMS,
    LABEL,
    PANELS,
    read,
    write,
    sha,
    verify,
    dev,
    buckets,
)
from r139_score import metric
from r140_rank import limits


def detail(z, y):
    a = metric(y, z.argmax(1))
    if np.any(y == 0) and np.any(y != 0):
        lim = limits(z, y == 0)
        a.update(
            lim,
            low=lim["min_fp"] / lim["negatives"],
            high=lim["max_tp"] / lim["positives"],
        )
    return a


def interval(rows, ix, y, m, b, single):
    strata = defaultdict(lambda: defaultdict(list))
    for i in ix:
        a = rows[i]
        key = (a["domain"], a["y"] if single else "")
        strata[key][a["group"]].append(i)
    rng = np.random.default_rng(152)
    blocks = []
    for families in strata.values():
        v = np.array(list(families.values()))
        blocks.append(v[rng.integers(len(v), size=(10000, len(v)))].reshape(10000, -1))
    ids = np.concatenate(blocks, axis=1)
    truth = y[ids]
    pos = truth == 0
    ranks = (95 * pos.sum(1) + 99) // 100
    valid = (ranks > 0) & (pos.sum(1) < ids.shape[1])
    assert valid.any()

    def draw(z):
        diff = z[:, 0] - z[:, 1:].max(1)
        vals = diff[ids]
        bound = -np.take_along_axis(
            np.sort(np.where(pos, -vals, np.inf), axis=1),
            np.maximum(ranks[:, None] - 1, 0),
            axis=1,
        )
        fpr = ((~pos) & (vals >= bound)).sum(1) / np.maximum((~pos).sum(1), 1)
        fpr[~valid] = np.nan
        acc = (z.argmax(1)[ids] == truth).mean(1)
        return np.stack([fpr, acc])

    u = draw(m)
    v = draw(b)
    return {
        k: np.nanquantile(x, [0.025, 0.975], axis=1).T.tolist()
        for k, x in (("main", u), ("base", v), ("delta", u - v))
    } | {"defined_ranking_draws": int(valid.sum())}


def effects(stats):
    out = {}
    for i, token in enumerate(("equal", "hard", "rank")):
        d = {}
        for k in ARMS:
            parts = k.split("-")
            if parts[i] != token:
                continue
            parts[i] = ("pool", "plain", "ce")[i]
            j = "-".join(parts)
            d[k] = {
                s: {
                    m: stats[k][s][m] - stats[j][s][m]
                    for m in ("low", "accuracy", "recall", "fpr", "clarify")
                }
                for s in PANELS
            }
        out[token] = d
    return out


def score():
    verify()
    info = read(D / "infer.json")
    assert info["sha"] == sha(D / "scores.npz") and info["fit"] == sha(D / "fit.json")
    rows = dev()
    ix = buckets(rows)
    y = np.array([LABEL.find(a["y"]) for a in rows])
    with np.load(D / "scores.npz") as data:
        z = dict(data)
    stats = {}
    for k, x in z.items():
        pred = x.argmax(1)
        record = {
            s: detail(x[ids], y[ids])
            for s, ids in ix.items()
            if s != "unclear" and max(ids) < len(x)
        }
        ids = ix["history"]
        record["double"] = int((pred[ids] == y[ids]).reshape(-1, 2).all(1).sum())
        record["unknown"] = Counter(LABEL[pred[i]] for i in ix["unclear"])
        stats[k] = record
    examples = [
        dict(r, pred={k: LABEL[v[i].argmax()] for k, v in z.items()})
        for i, r in enumerate(rows[:192])
    ]
    ci = {
        s: interval(rows, ix[s], y, z[MAIN], z[BASE], s == "single")
        for s in ("single", "history")
    }
    return dict(arms=stats, interval=ci, effects=effects(stats)), examples


if __name__ == "__main__":
    res, examples = score()
    write(D / "metrics.json", res)
    write(D / "examples.json", examples)
    print(res["interval"])
    for k, d in res["arms"].items():
        if k.endswith("-zero"):
            continue
        a = d["single"]
        print(
            k,
            a["min_fp"],
            a["max_tp"],
            [round(a[s] * 100, 2) for s in ("accuracy", "recall", "fpr", "clarify")],
            round(100 * d["history"]["accuracy"], 2),
        )
