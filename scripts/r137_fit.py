"""Fit frozen-encoder, weighted least squares readouts using train only."""

from time import perf_counter
import random
import numpy as np
from r133_input import K, D, MAIN, train, verify, sample, write, sha, LABEL


def encode(reader, states):
    from laya.common import serialize_state

    texts = {
        v: [serialize_state(s[-1:] if v == "q" else s) for s in states]
        for v in ("q", "full")
    }
    unique = list(dict.fromkeys(texts["full"] + texts["q"]))
    ordered = sorted(unique, key=len)
    x = np.vstack(
        [reader.encode(ordered[i : i + 24])[0] for i in range(0, len(ordered), 24)]
    )
    bank = dict(zip(ordered, x, strict=True))
    return {v: np.stack([bank[t] for t in arr]) for v, arr in texts.items()}, len(bank)


def ridge(x, y, w):
    x = x.astype(np.float64)
    w = w / w.sum()
    a = w @ x
    b = w @ y
    c = x - a
    z = c.T * w
    mat = z @ c
    mat.flat[:: len(mat) + 1] += 0.001
    coef = np.linalg.solve(mat, z @ (y - b))
    return coef, b - a @ coef


def weights(v2, subset, k):
    if k == "equal":
        return np.where(v2, 0.5 / v2.sum(), 0.5 / (~v2).sum())
    return {"v2": v2, "v3": ~v2, "v3small": subset, "pool": np.ones(len(v2))}[k].astype(
        float
    )


def folds(rows):
    rng = random.Random(138)
    ids = {}
    for kind in ("v2", "v3"):
        pool = sorted(set(r["group"] for r in rows if r["kind"] == kind))
        rng.shuffle(pool)
        ids.update({g: i % 5 for i, g in enumerate(pool)})
    return np.array([ids[r["group"]] for r in rows])


def select(y, oof):
    grid = []
    for i in range(-12, 13):
        bias = i / 40
        p = (oof + [bias, 0, 0]).argmax(1)
        r = (p[y == 0] == 0).mean()
        f = (p[y != 0] == 0).mean()
        c = (p[y == 2] == 2).mean()
        gap = max(0, 0.95 - r) + max(0, f - 0.10) + max(0, 0.90 - c)
        grid.append(
            dict(
                bias=bias,
                recall=r,
                fpr=f,
                clarify=c,
                gap=round(gap, 10),
                accuracy=(p == y).mean(),
            )
        )
    return min(
        grid, key=lambda t: (t["gap"], -t["accuracy"], abs(t["bias"]), t["bias"])
    )["bias"], grid


def fit(rows, x):
    groups = sample(rows)
    sub = np.array([r["group"] in groups for r in rows])
    v2 = np.array([r["kind"] == "v2" for r in rows])
    y = np.array([LABEL.index(r["y"]) for r in rows])
    labels = np.eye(3)[y]
    heads = {}
    fold = folds(rows)
    oof = np.zeros_like(labels)
    for j in range(5):
        t = fold != j
        w, b = ridge(x["full"][t], labels[t], weights(v2[t], sub[t], "equal"))
        oof[~t] = x["full"][~t] @ w + b
    bias, grid = select(y, oof)
    meta = {}
    for k in ["v2", "v3small", "v3", "pool", "equal"]:
        weights_k = weights(v2, sub, k)
        for v in x:
            start = perf_counter()
            w, b = ridge(x[v], labels, weights_k)
            key = f"{k}-{v}"
            heads[key] = np.vstack([w, b])
            meta[key] = dict(
                rows=int((weights_k > 0).sum()), seconds=perf_counter() - start
            )
    np.savez(K / "models.npz", **heads)
    np.savez(D / "oof.npz", scores=oof, y=y, fold=fold)
    return dict(
        bias=bias,
        grid=grid,
        models=meta,
        small_groups=sorted(groups),
        sha=sha(K / "models.npz"),
        main=MAIN,
    )


def main():
    from r107_models import init, Reader

    verify()
    init()
    reader = Reader("B", "mps")
    assert reader.dtype == "torch.float32"
    rows = train()
    start = perf_counter()
    x, n = encode(reader, [r["state"] for r in rows])
    t = perf_counter()
    meta = fit(rows, x)
    meta.update(
        encode_s=t - start,
        fit_s=perf_counter() - t,
        unique=n,
        device="mps",
        dtype=reader.dtype,
        lock=sha(D / "lock.json"),
    )
    write(D / "fit.json", meta)
    print(meta["unique"], meta["encode_s"], meta["fit_s"], meta["bias"])


if __name__ == "__main__":
    main()
