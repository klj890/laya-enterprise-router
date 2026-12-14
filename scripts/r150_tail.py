"""Scalar single-item deletion and fixed recall frontier, post hoc."""

from collections import Counter
from r143_data import D, BASE, MAIN, fresh, read, sha, write
import numpy as np


def frontier(m, items, goal):
    p = sorted([m[i] for i, r in items if r["y"] == "R"], reverse=True)
    boundary = p[(goal * len(p) + 99) // 100 - 1]
    return sum(1 for i, r in items if r["y"] != "R" and m[i] >= boundary)


def tail():
    assert read(D / "infer.json")["sha"] == sha(D / "scores.npz")
    items = [(i, r) for i, r in enumerate(fresh()) if r["source"] == "single"]
    out = {}
    with np.load(D / "scores.npz") as z:
        scores = {
            k: {i: float(z[k][i, 0] - max(z[k][i, 1:])) for i, r in items}
            for k in (MAIN, BASE)
        }
    for k, m in scores.items():
        ranks = sorted((v, i) for i, v in m.items() if items_by_label(items, i) == "R")
        out[k] = dict(
            curve={str(g): frontier(m, items, g) for g in [85, 90, 95, 98, 100]},
            last=[
                dict(
                    i=i,
                    q=list(fresh())[i]["state"][-1]["content"],
                    above=sum(1 for j, r in items if r["y"] != "R" and m[j] >= v),
                )
                for v, i in ranks[:6]
            ],
        )
    diff = []
    for i, _ in items:
        work = [a for a in items if a[0] != i]
        delta = frontier(scores[MAIN], work, 95) - frontier(scores[BASE], work, 95)
        diff.append(
            dict(
                index=i,
                delta=delta,
                denominator=sum(1 for _, r in work if r["y"] != "R"),
            )
        )
    out["deletions"] = diff
    out["count_delta"] = dict(Counter(str(a["delta"]) for a in diff))
    return out


def items_by_label(items, i):
    return next(r["y"] for j, r in items if i == j)


if __name__ == "__main__":
    a = tail()
    write(D / "tail.json", a)
    print(a[MAIN]["curve"], a[BASE]["curve"], a["count_delta"])
