"""Fixed-budget fit. Only the R48 train partition is accepted here."""

from time import perf_counter
import numpy as np
import torch
from torch import nn
from r52_evaluate import W, ROOT, read, write, sha, E, SEEDS
from r49_heads import weight, targets, lp, TTTHead
from r53_features import lexical, design

D = ROOT / "reports/evidence/r62"
K = ROOT / "checkpoints/r62"
M = ROOT / "reports/evidence/r48/mps"


def expand(rows):
    own = {
        (r["family"], r["q"]): r["h"]
        for r in rows
        if r["kind"] == "system" and r["width"] == 1
    }
    more = []
    for i, r in enumerate(rows):
        if r["kind"] == "quad" and r["col"] < 2:
            # Add an irrelevant note of unchanged meaning on either side.
            pair = [r["h"], "档案室印章交接本放在左栏。"]
            if r["row"] == 1:
                pair.reverse()
            more.append((i, dict(r, h="\n".join(pair), rid=r["rid"] + "-note")))
        if r["kind"] == "system" and r["factor"] == "valid":
            h = own[r["family"], r["q"]]
            lines = r["h"].splitlines()
            assert h and lines.count(h) == 1
            lines.remove(h)
            more.append(
                (
                    i,
                    dict(
                        r,
                        h="\n".join(lines),
                        execution="retrieve",
                        factor="missing",
                        rid=r["rid"] + "-del",
                    ),
                )
            )
    return more


def network(d, mode):
    return (
        nn.Linear(d, 4)
        if mode == "linear"
        else nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 3))
    )


def train(x, rs, seed, mode):
    torch.manual_seed(seed)
    x = torch.from_numpy(x)
    u = x.mean(0)
    s = x.std(0, correction=0)
    # A coordinate that never varies at fit time carries no information.
    s = torch.where(s < 1e-4, torch.ones_like(s), s)
    z = (x - u) / s
    m = network(x.shape[1], mode)
    y = torch.tensor(targets(rs))
    w = (
        torch.ones(len(rs))
        if mode == "linear"
        else torch.tensor(weight(rs) * len(rs), dtype=torch.float32)
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    batches = []
    losses = []
    for step in range(240):
        if not batches:
            batches = list(torch.randperm(len(y)).split(128))
        ids = batches.pop(0)
        loss = (-lp(mode, m(z[ids]))[torch.arange(len(ids)), y[ids]] * w[ids]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return dict(
        u=u.numpy(), s=s.numpy(), **{k: v.numpy() for k, v in m.state_dict().items()}
    ), losses


def pca(z, m):
    return ((z - m["mu"]) / m["sd"] - m["c"]) @ m["P"] / m["s"]


def fit():
    torch.set_num_threads(2)
    frozen = read(D / "design.json")
    assert all(sha(ROOT / p) == h for p, h in frozen.items())
    meta = read(M / "B-train.json")
    assert meta["data"] == sha(W / "train.json") and meta["files"][
        "B-train.npz"
    ] == sha(W / "B-train.npz")
    data = read(W / "train.json")["train"]
    ix = [i for i, r in enumerate(data) if r["part"] == "fit"]
    rs = [data[i] for i in ix]
    assert len(rs) == 3840 and len({r["component"] for r in rs}) == 64
    with np.load(W / "B-train.npz") as src:
        x = src["x"][ix]
        raw = src["raw"][ix]
    more = expand(rs)
    ext = rs + [r for i, r in more]
    signals = lexical(ext)
    q = x[[*range(len(rs)), *[i for i, r in more]], :768]
    stats = {}

    def store(key, z, mode, arr, loss, start):
        elapsed = perf_counter() - start
        path = K / (key + ".npz")
        np.savez(path, **arr)
        stats[key] = dict(
            mode=mode, shape=list(z.shape), loss=loss, sha=sha(path), seconds=elapsed
        )
        print(key, z.shape, round(elapsed, 2), flush=True)

    for name, z in [("J", raw), ("X", x)]:
        start = perf_counter()
        model = TTTHead(E).fit(z, [r["execution"] for r in rs])
        params = {k: getattr(model, k) for k in ("mu", "sd", "c", "P", "s", "W", "b")}
        if name == "J":
            with np.load(W / "B-ttt-8-0.npz") as old:
                assert np.allclose(
                    pca(z, params) @ params["W"] + params["b"],
                    pca(z, old) @ old["W"] + old["b"],
                    atol=1e-3,
                )
        store(name + "-ttt", z, "ttt", params, [], start)
        pc = pca(z, params)
        for tag, v in [("lin", z), ("pca", pc)]:
            for seed in SEEDS:
                start = perf_counter()
                arr, loss = train(v, rs, seed, "linear")
                store(f"{name}-{tag}-{seed}", v, "linear", arr, loss, start)
    for name, n in [
        ("Q", 8),
        ("L", 8),
        ("QL", 8),
        ("plus", 2),
        ("plus", 4),
        ("plus", 8),
    ]:
        pool = ext if name == "plus" else rs
        j = [i for i, r in enumerate(pool) if r["group_index"] < n]
        z = design(name, q[j], signals[j])
        for seed in SEEDS:
            start = perf_counter()
            arr, loss = train(z, [pool[i] for i in j], seed, "chain")
            store(f"{name}-{n}-{seed}", z, "chain", arr, loss, start)
    for seed in SEEDS:
        key = f"B-chain-8-{seed}"
        assert sha(W / (key + ".npz")) == read(M / "B-fit.json")["models"][key]["sha"]
    write(
        D / "fit.json",
        dict(models=stats, added=len(more), design=sha(D / "design.json")),
    )


if __name__ == "__main__":
    fit()
