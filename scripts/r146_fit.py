"""Nested group OOF hard-negative weighting and ranking. Train inputs only."""

from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from r143_data import D, K, ARMS, LABEL, train, verify, sha, write
from r137_fit import ridge, folds


def encode_states(reader, states):
    from laya.common import serialize_state

    texts = [serialize_state(s) for s in states]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    x = np.vstack(
        [
            reader.encode([texts[j] for j in order[i : i + 24]])[0]
            for i in range(0, len(order), 24)
        ]
    )
    return x[np.argsort(order)]


def inner(x, y, origin, fold):
    out = np.empty((len(x), 3))
    for j in sorted(set(fold)):
        t = fold != j
        v = origin[t]
        wt = np.where(v, 0.5 / v.sum(), 0.5 / (~v).sum())
        w, b = ridge(x[t], np.eye(3)[y[t]], wt)
        out[~t] = x[~t] @ w + b
    return out[:, 0] - out[:, 1:].max(1)


def weights(key, y, origin, m):
    src, kind, _ = key.split("-")
    w = (
        np.ones(len(y)) / len(y)
        if src == "pool"
        else np.where(origin, 0.5 / origin.sum(), 0.5 / (~origin).sum())
    )
    if kind == "hard":
        for v in (True, False):
            for a in (1, 2):
                ids = np.flatnonzero((y == a) & (origin == v))
                pick = ids[np.argsort(-m[ids], kind="stable")[: (len(ids) + 3) // 4]]
                mass = w[ids].sum()
                w[pick] *= 3
                w[ids] *= mass / w[ids].sum()
    return w


def fit(x, y, w, ranking):
    start = perf_counter()
    pos = np.flatnonzero(y == 0)
    neg = np.flatnonzero(y != 0)
    ids = np.random.default_rng(146).choice(
        neg, (len(pos), 64), p=w[neg] / w[neg].sum()
    )
    x = torch.as_tensor(x, dtype=torch.double)
    y = torch.as_tensor(y)
    w = torch.as_tensor(w)
    v = w[pos] / w[pos].sum()
    coef = torch.zeros((x.shape[1] + 1, 3), dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [coef],
        max_iter=60,
        max_eval=100,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
    )
    history = []

    def closure():
        optimizer.zero_grad()
        z = x @ coef[:-1] + coef[-1]
        ce = (w * F.cross_entropy(z, y, reduction="none")).sum()
        loss = ce + 0.00005 * coef[:-1].square().sum()
        if ranking:
            margin = z[:, 0] - torch.logsumexp(z[:, 1:], 1)
            rank = (v * F.softplus(margin[ids] - margin[pos, None]).mean(1)).sum()
            loss = loss + 0.5 * rank
        loss.backward()
        history.append([loss.item(), ce.item(), float(coef.grad.abs().max())])
        return loss

    optimizer.step(closure)
    closure()
    assert np.isfinite(history).all()
    return coef.detach().numpy().copy(), dict(
        seconds=perf_counter() - start,
        steps=optimizer.state[coef]["n_iter"],
        evaluations=history,
    )


def select(out, y, origin):
    grid = []
    for i in range(-80, 81):
        bias = i / 20
        pred = (out + [bias, 0, 0]).argmax(1)
        row = dict(bias=bias)
        for name, mask in (("v2", origin), ("v3", ~origin)):
            p = pred[mask]
            a = y[mask]
            r = float((p[a == 0] == 0).mean())
            f = float((p[a != 0] == 0).mean())
            c = float((p[a == 2] == 2).mean())
            row[name] = dict(
                recall=r,
                fpr=f,
                clarify=c,
                accuracy=float((p == a).mean()),
                gap=round(max(0.95 - r, 0) + max(f - 0.1, 0) + max(0.9 - c, 0), 10),
            )
        row["max_gap"] = max(row["v2"]["gap"], row["v3"]["gap"])
        row["avg"] = round((row["v2"]["accuracy"] + row["v3"]["accuracy"]) / 2, 10)
        grid.append(row)
    return min(
        grid, key=lambda a: (a["max_gap"], -a["avg"], abs(a["bias"]), a["bias"])
    ), grid


def main():
    from r107_models import init, Reader

    verify()
    init()
    reader = Reader("B", "mps")
    assert reader.dtype == "torch.float32"
    rows = train()
    t = perf_counter()
    x = encode_states(reader, [r["state"] for r in rows]).astype(float)
    start = perf_counter()
    fold = folds(rows)
    origin = np.array([r["kind"] == "v2" for r in rows])
    y = np.array([LABEL.index(r["y"]) for r in rows])
    models = {}
    oof = {k: np.full((len(rows), 3), np.nan) for k in ARMS}
    traces = {}
    margins = {}
    for j in [0, 1, 2, 3, 4, -1]:
        t_idx = fold != j
        m = inner(x[t_idx], y[t_idx], origin[t_idx], fold[t_idx])
        margins[str(j)] = m
        traces[str(j)] = {}
        for k in ARMS:
            wt = weights(k, y[t_idx], origin[t_idx], m)
            a, meta = fit(x[t_idx], y[t_idx], wt, k.endswith("rank"))
            traces[str(j)][k] = meta
            if j == -1:
                models[k] = a
            else:
                oof[k][~t_idx] = x[~t_idx] @ a[:-1] + a[-1]
        print("outer", j, round(perf_counter() - start, 2), flush=True)
    assert all(np.isfinite(z).all() for z in oof.values())
    selected = {}
    grids = {}
    for k in ARMS:
        selected[k], grids[k] = select(oof[k], y, origin)
    np.savez(K / "models.npz", **models)
    np.savez(D / "oof.npz", y=y, origin=origin, fold=fold, **oof)
    np.savez(D / "mining.npz", **margins)
    write(D / "optimization.json", traces)
    write(D / "grid.json", grids)
    write(
        D / "fit.json",
        dict(
            encode_s=start - t,
            training_s=perf_counter() - start,
            device="mps",
            dtype=reader.dtype,
            head="CPU float64",
            selected=selected,
            sha=sha(K / "models.npz"),
            lock=sha(D / "lock.json"),
        ),
    )


if __name__ == "__main__":
    main()
