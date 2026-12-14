"""Grouped learning and calibration. No access to confirmation in fit()."""

from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import math
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from vegaml.ttt import TTTHead
from r48_reader import read, save, sha, OUT

E = ("retrieve", "direct", "live_tool", "clarify")
SEEDS = (42, 17, 73)


def targets(rows):
    return np.array([E.index(r["execution"]) for r in rows])


def coarse(y):
    return np.array([0, 1, 1, 2])[y]


def combine(p):
    return np.stack([p[:, 0], p[:, 1] + p[:, 2], p[:, 3]], axis=1)


def actions(p):
    v = combine(p).argmax(1)
    return np.where(v == 0, 0, np.where(v == 2, 3, np.where(p[:, 1] >= p[:, 2], 1, 2)))


def net(name):
    if name == "linear":
        return nn.Linear(2305, 4)
    return nn.Sequential(
        nn.Linear(2305, 32), nn.GELU(), nn.Linear(32, 3 if name == "chain" else 4)
    )


def lp(name, z):
    if name == "linear":
        return z.log_softmax(1)
    if name == "ind":
        t = F.logsigmoid(z)
        return t - t.logsumexp(1, keepdim=True)
    c, t, a = z.unbind(1)
    clear = F.logsigmoid(-c)
    kb = clear + F.logsigmoid(-t)
    return torch.stack(
        [
            kb + F.logsigmoid(-a),
            kb + F.logsigmoid(a),
            clear + F.logsigmoid(t),
            F.logsigmoid(c),
        ],
        1,
    )


def weight(rows):
    c = Counter(r["rid"] for r in rows)
    return np.array([1 / c[r["rid"]] for r in rows], dtype=float) / len(c)


def learn(name, seed, x, rs, steps):
    torch.manual_seed(seed)
    mean = x.mean(0)
    sd = x.std(0, correction=0).clamp_min(1e-4)
    z = (x - mean) / sd
    y = torch.tensor(targets(rs))
    w = torch.tensor(weight(rs) * len(rs), dtype=torch.float32)
    m = net(name)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    losses = []
    batches = []
    for j in range(steps):
        if not batches:
            batches = list(torch.randperm(len(y)).split(128))
        ids = batches.pop(0)
        logits = m(z[ids])
        if name == "ind":
            loss = F.binary_cross_entropy_with_logits(
                logits, F.one_hot(y[ids], 4).float(), reduction="none"
            ).mean(1)
        else:
            loss = -lp(name, logits)[torch.arange(len(ids)), y[ids]]
        obj = (loss * w[ids]).mean()
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
        losses.append(float(obj.detach()))
    return (mean, sd, m.eval()), losses


@torch.no_grad()
def infer(name, m, x):
    u, s, g = m
    p = lp(name, g((torch.as_tensor(x) - u) / s)).exp().numpy()
    assert np.isfinite(p).all() and abs(p.sum(1) - 1).max() < 1e-5
    return p


def temp(p, t):
    x = np.log(np.maximum(p.astype(float), 1e-30)) / t
    ex = np.exp(x - x.max(1, keepdims=True))
    return ex / ex.sum(1, keepdims=True)


def cutoff(scores, alpha=0.1):
    n = len(scores)
    rank = math.ceil((1 - alpha) * (n + 1))
    return sorted(scores)[rank - 1] if rank <= n else 1.0


def calibrate(rows, p):
    z = combine(p)
    y = coarse(targets(rows))

    def ix(part):
        return [i for i, r in enumerate(rows) if r["part"] == part]

    ti = ix("temp")
    ci = ix("conf")
    w = weight([rows[i] for i in ti])

    def loss(t):
        return float(
            -w @ np.log(np.maximum(1e-30, temp(z[ti], t)[np.arange(len(ti)), y[ti]]))
        )

    grid = {k / 10: loss(k / 10) for k in range(5, 51)}
    selected = min(grid, key=grid.get)
    pc = temp(z, selected)
    groups = defaultdict(list)
    for i in ci:
        groups[rows[i]["component"]].append(float(1 - pc[i, y[i]]))
    assert len(groups) == 40
    scores = {k: max(v) for k, v in groups.items()}
    return dict(
        T=selected, q=cutoff(list(scores.values())), loss=grid, max_scores=scores
    )


def bank(arm, k):
    path = f"{arm}-{k}.npz"
    part = "train" if k in ("train", "dev", "lang") else "confirm"
    meta = read(OUT / f"{arm}-{part}.json")
    assert meta["files"][path] == sha(path) and meta["data"] == sha(part + ".json")
    with np.load(path) as t:
        return t["x"], t["raw"]


def store(key, name, m):
    path = Path(key + ".npz")
    if name == "ttt":
        np.savez(
            path, **{k: getattr(m, k) for k in ("mu", "sd", "c", "P", "s", "W", "b")}
        )
    else:
        u, s, g = m
        np.savez(
            path,
            mu=u.numpy(),
            sd=s.numpy(),
            **{k: v.numpy() for k, v in g.state_dict().items()},
        )
    return sha(path)


def restore(key, rec):
    path = Path(key + ".npz")
    assert sha(path) == rec["sha"]
    name = rec["name"]
    with np.load(path, allow_pickle=False) as t:
        if name == "ttt":
            model = TTTHead(E)
            for k in t.files:
                setattr(model, k, t[k])
            model.ready = True
            return model
        g = net(name)
        g.load_state_dict({k: torch.tensor(t[k]) for k in g.state_dict()})
        return torch.from_numpy(t["mu"]), torch.from_numpy(t["sd"]), g.eval()


def ttt(m, raw):
    z = ((raw - m.mu) / m.sd - m.c) @ m.P / m.s
    logits = z @ m.W + m.b
    e = np.exp(logits - logits.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    assert np.allclose(p[0], list(m.predict(raw[0]).values()), atol=2e-5)
    return p


def fit(arm):
    path = OUT / (arm + "-fit.json")
    assert not path.exists()
    rows = read("train.json")["train"]
    x, raw = bank(arm, "train")
    x = torch.from_numpy(x)
    result = {}
    part = [
        {r["component"] for r in rows if r["part"] == k}
        for k in ("fit", "temp", "conf")
    ]
    assert sum(map(len, part)) == len(set.union(*part)) == 128
    full = [i for i, r in enumerate(rows) if r["part"] == "fit"]
    steps = math.ceil(len(full) / 128) * 8
    cache = {}
    for name, count in [
        ("linear", 8),
        ("ind", 8),
        ("chain", 2),
        ("chain", 4),
        ("chain", 8),
        ("ttt", 8),
    ]:
        fit_ids = [i for i in full if rows[i]["group_index"] < count]
        tr = [rows[i] for i in fit_ids]
        for seed in SEEDS if name != "ttt" else [0]:
            key = f"{arm}-{name}-{count}-{seed}"
            t = perf_counter()
            if name == "ttt":
                model = TTTHead(E).fit(raw[fit_ids], [r["execution"] for r in tr])
                p = ttt(model, raw)
                losses = []
            else:
                model, losses = learn(name, seed, x[fit_ids], tr, steps)
                p = infer(name, model, x)
            elapsed = perf_counter() - t
            config = calibrate(rows, p)
            result[key] = dict(
                name=name,
                groups=count,
                rows=len(tr),
                steps=len(losses),
                losses=losses,
                seconds=elapsed,
                cal=config,
                sha=store(key, name, model),
            )
            cache[key] = p[[i for i, r in enumerate(rows) if r["part"] != "fit"]]
            print(
                key, round(elapsed, 2), config["T"], round(config["q"], 4), flush=True
            )
    np.savez_compressed(OUT / (arm + "-cal.npz"), **cache)
    save(path, dict(models=result, code=sha(__file__), data=sha("train.json")))


def score(arm, k):
    x, raw = bank(arm, k)
    output = {}
    rec = read(OUT / (arm + "-fit.json"))
    assert rec["code"] == sha(__file__) and rec["data"] == sha("train.json")
    for key, entry in rec["models"].items():
        m = restore(key, entry)
        name = entry["name"]
        p = ttt(m, raw) if name == "ttt" else infer(name, m, x)
        assert np.isfinite(p).all() and abs(p.sum(1) - 1).max() < 1e-5
        output[key] = p
    np.savez_compressed(OUT / f"{arm}-{k}-p.npz", **output)
    print(arm, k, len(output), len(x), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for cmd in sys.argv[2:]:
        if cmd == "fit":
            fit(sys.argv[1])
        else:
            score(sys.argv[1], cmd)
