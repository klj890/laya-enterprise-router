"""Paired, stratified uncertainty and complete operational trade-offs."""

from collections import Counter, defaultdict
import numpy as np
from r153_inputs import (
    BASE,
    MAIN,
    D,
    AUTH,
    ARMS,
    LABEL,
    rows,
    groups,
    verify,
    sha,
    read,
    write,
)
from r150_score import detail


def margin(z):
    return z[:, 0] - z[:, 1:].max(1)


def point(m, y, ids, rate):
    ids = np.asarray(ids)
    pos = m[ids[y[ids] == 0]]
    neg = m[ids[y[ids] != 0]]
    rank = (int(rate) * len(pos) + 99) // 100
    bound = np.sort(pos)[-rank]
    return int((neg >= bound).sum())


def resample(r, ix, y, m, b):
    layers = defaultdict(lambda: defaultdict(list))
    for i in ix:
        row = r[i]
        layers[(row["author"], row["domain"], row["kind"])][row["group"]].append(i)
    rng = np.random.default_rng(162)
    pairs = []
    cs = []
    for key, bucket in layers.items():
        v = np.asarray(list(bucket.values()))
        assert v.shape in [(5, 2), (5, 1)]
        sampled = v[rng.integers(len(v), size=(10000, len(v)))]
        if key[-1] == "C":
            cs.append(sampled[:, :, 0])
        else:
            pairs.append(sampled)
    g = np.concatenate(pairs, axis=1)
    cc = np.concatenate(cs, axis=1)
    assert g.shape == (10000, 400, 2) and cc.shape == (10000, 80)
    measures = []
    for z in (m, b):
        x = margin(z)
        correct = z.argmax(1) == y[: len(z)]
        out = []
        for j in range(0, 10000, 500):
            sl = slice(j, j + 500)
            p = g[sl, :, 0]
            n = np.column_stack([g[sl, :, 1], cc[sl]])
            thresh = np.partition(x[p], 20, axis=1)[:, 20:21]
            fp = (x[n] >= thresh).mean(1)
            a = (correct[p].sum(1) + correct[n].sum(1)) / 880
            out.append(
                np.stack(
                    [
                        fp,
                        a,
                        correct[p].mean(1),
                        (correct[p] & correct[n[:, :400]]).mean(1),
                    ],
                    axis=1,
                )
            )
        measures.append(np.vstack(out))
    a, d = measures
    return {
        k: np.quantile(v, [0.025, 0.975], axis=0).T.tolist()
        for k, v in (("main", a), ("base", d), ("delta", a - d))
    }


def sensitivity(r, ix, y, z):
    masks = {k: margin(z[k]) for k in (MAIN, BASE)}
    authors = {}
    for author in AUTH:
        ids = [i for i in ix if r[i]["author"] != author]
        authors[author] = {k: point(m, y, ids, 95) for k, m in masks.items()}
    by_group = defaultdict(list)
    for i in ix:
        by_group[r[i]["group"]].append(i)
    pairs = {g: ids for g, ids in by_group.items() if len(ids) == 2}
    assert len(pairs) == 400
    deletion = {}
    for g, ids in pairs.items():
        rest = [i for i in ix if i not in ids]
        deletion[g] = point(masks[MAIN], y, rest, 95) - point(masks[BASE], y, rest, 95)
    hardest = {}
    for k, m in masks.items():
        neg = [i for i in ix if y[i] != 0]
        hardest[k] = [
            dict(
                i=i,
                group=r[i]["group"],
                text=r[i]["state"][-1]["content"],
                above=int((m[neg] >= m[i]).sum()),
            )
            for i in sorted([i for i in ix if y[i] == 0], key=lambda i: m[i])[:25]
        ]
    return dict(without_author=authors, without_pair=deletion, tail=hardest)


def score():
    verify()
    log = read(D / "infer.json")
    assert log["sha"] == sha(D / "scores.npz") and log["fit"] == sha(D / "fit.json")
    allrows = rows()
    ix = groups(allrows)
    y = np.array([LABEL.find(r["y"]) for r in allrows])
    with np.load(D / "scores.npz") as f:
        z = dict(f)
    result = {}
    for k, v in z.items():
        a = {s: detail(v[ids], y[ids]) for s, ids in ix.items() if max(ids) < len(v)}
        pred = v.argmax(1)
        ids = ix["RS"]
        assert np.array_equal(y[ids].reshape(-1, 2), np.tile([0, 1], (400, 1)))
        a["both"] = int((pred[ids] == y[ids]).reshape(-1, 2).all(1).sum())
        a["u"] = Counter(
            LABEL[pred[i]] for i, r in enumerate(allrows[:896]) if r["source"] == "U"
        )
        a["curve"] = {str(n): point(margin(v), y, ix["new"], n) for n in range(85, 101)}
        result[k] = a
    examples = [
        dict(r, pred={k: LABEL[v[i].argmax()] for k, v in z.items()})
        for i, r in enumerate(allrows[:896])
    ]
    ci = resample(allrows, ix["new"], y, z[MAIN], z[BASE])
    robustness = sensitivity(allrows, ix["new"], y, z)
    comparisons = {}
    for k in ARMS:
        a, mode = k.split("-")
        others = []
        if mode == "max":
            others.append(a + "-smooth")
        if a in ("pos", "neg"):
            others.append("plain-" + mode)
        if a == "both":
            others.extend(["neg-" + mode, "pos-" + mode])
        for j in others:
            comparisons[k + " vs " + j] = {
                col: result[k]["new"][col] - result[j]["new"][col]
                for col in ("min_fp", "max_tp", "accuracy", "recall", "fpr", "clarify")
            }
    return dict(arms=result, interval=ci, contrasts=comparisons), examples, robustness


if __name__ == "__main__":
    res, ex, s = score()
    write(D / "metrics.json", res)
    write(D / "examples.json", ex)
    write(D / "sensitivity.json", s)
    for k, d in res["arms"].items():
        if k.endswith("zero"):
            continue
        a = d["new"]
        print(
            k,
            a["min_fp"],
            a["max_tp"],
            d["both"],
            *[round(a[u] * 100, 2) for u in ("accuracy", "recall", "fpr", "clarify")],
        )
    print(
        res["interval"]["delta"],
        s["without_author"],
        Counter(s["without_pair"].values()),
    )
