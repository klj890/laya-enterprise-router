"""R156-158. Train-only mining, crossed positive/negative weighting and margins."""

from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from r153_inputs import D, K, ARMS, OLD, LABEL, train, verify, sha, write
from r146_fit import encode_states, inner, select, folds


def weights(key, y, origin, m):
    kind = key.split("-")[0]
    hard = {"plain": (), "neg": (1, 2), "pos": (0,), "both": (0, 1, 2)}[kind]
    w = np.where(origin, 0.5 / origin.sum(), 0.5 / (~origin).sum())
    for v in (True, False):
        for a in hard:
            ids = np.flatnonzero((origin == v) & (y == a))
            order = np.argsort(m[ids] if a == 0 else -m[ids], kind="stable")
            mass = w[ids].sum()
            w[ids[order[: (len(ids) + 3) // 4]]] *= 3
            w[ids] *= mass / w[ids].sum()
    return w


def difference(z, mode):
    other = torch.logsumexp(z[:, 1:], 1) if mode == "smooth" else z[:, 1:].amax(1)
    return z[:, 0] - other


def fit(x, y, w, mode, initial=None):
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
    if initial is not None:
        coef = torch.tensor(initial, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [coef],
        max_iter=60 if initial is None else 180,
        max_eval=100 if initial is None else 270,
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
        if mode in ("smooth", "max"):
            margin = difference(z, mode)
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
            a, meta = fit(x[t_idx], y[t_idx], wt, k.split("-")[1])
            traces[str(j)][k] = meta
            if j == -1:
                models[k] = a
            else:
                oof[k][~t_idx] = x[~t_idx] @ a[:-1] + a[-1]
        print("outer", j, round(perf_counter() - start, 2), flush=True)
    assert all(np.isfinite(z).all() for z in oof.values())
    with np.load(OLD / "mining.npz") as before:
        assert all(np.allclose(margins[key], before[key], atol=1e-5) for key in margins)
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

    continuation = {}
    for k, a in models.items():
        wt = weights(k, y, origin, margins["-1"])
        b, t2 = fit(x, y, wt, k.split("-")[1], a)

        def pred(arr):
            return (x @ arr[:-1] + arr[-1] + [selected[k]["bias"], 0, 0]).argmax(1)

        continuation[k] = dict(
            changes=int((pred(a) != pred(b)).sum()),
            initial=t2["evaluations"][0],
            last=t2["evaluations"][-1],
            steps=t2["steps"],
        )
    write(D / "continuation.json", continuation)


if __name__ == "__main__":
    main()
