"""R95–98 paired training within previously designated fit families."""

from time import perf_counter
from collections import Counter
from itertools import product
import numpy as np
import torch
from r67_fit import M, W, SEEDS, derive, sha, design
from r49_heads import weight, targets, lp
from r48_reader import Reader, state, sync
from r93_fitdata import D, K, ROOT, read, write
from r88_fit import model
from r87_features import clean, measures


def fit(z, y, w, n0, arch, seed, coefficient, margin, flip):
    torch.manual_seed(seed)
    m = model(z.shape[1], arch)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    traces = []
    pairs = torch.arange(n0, len(z)).view(-1, 2)
    assert torch.equal(y[pairs[:, 0]], y[pairs[:, 1]])
    work = []
    rng = torch.Generator().manual_seed(11000 + seed)
    assert (y[flip[:, 0]] != y[flip[:, 1]]).all()

    for step in range(240):
        if not work:
            work = list(torch.randperm(len(y)).split(128))
        ix = work.pop(0)
        loss = (-lp("chain", m(z[ix]))[torch.arange(len(ix)), y[ix]] * w[ix]).mean()
        # Same matched pairs and RNG path for all arms, including zero penalty.
        pair = pairs[torch.randint(len(pairs), (32,))]
        probs = lp("chain", m(z[pair.flatten()])).exp().view(-1, 2, 4)
        consistency = (probs[:, 0] - probs[:, 1]).square().sum(1).mean()
        pick = flip[torch.randint(len(flip), (32,), generator=rng)]
        p = lp("chain", m(z[pick.flatten()])).exp().view(32, 2, 4)
        own = y[pick]
        diff = p.gather(2, own.unsqueeze(-1)) - p.gather(2, own.flip(1).unsqueeze(-1))
        contrast = (0.2 - diff).relu().mean()
        objective = loss + coefficient * consistency + margin * contrast
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        traces.append(
            [
                float(loss.detach()),
                float(consistency.detach()),
                float(contrast.detach()),
            ]
        )
    return {k: v.numpy() for k, v in m.state_dict().items()}, traces


def main():
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    for p, h in read(D / "design.json").items():
        assert sha(ROOT / p) == h
    meta = read(M / "B-train.json")
    assert meta["data"] == sha(W / "train.json") and meta["files"][
        "B-train.npz"
    ] == sha(W / "B-train.npz")
    data = read(W / "train.json")["train"]
    ids = [i for i, r in enumerate(data) if r["part"] == "fit"]
    old = derive([data[i] for i in ids], "111")
    with np.load(W / "B-train.npz") as f:
        orig = f["x"][ids, :768][[i for i, r in old]]
    base = [r for _, r in old]
    assert all(clean(r["q"], "scope") == r["q"] for r in base)
    raw = read(D / "extra.json")
    queries = sorted(
        {
            clean(r["q"], "scope")
            for rs in [raw["common"], *raw["arms"].values()]
            for r in rs
        },
        key=lambda s: (len(s), s),
    )
    reader = Reader("B", "mps")
    bank = {}
    t = perf_counter()
    for j in range(0, len(queries), 16):
        block = queries[j : j + 16]
        bank.update(
            zip(block, reader.encode([state([s]) for s in block])[0], strict=True)
        )
    sync()
    enc = dict(
        n=len(queries),
        load=reader.load,
        seconds=perf_counter() - t,
        device=reader.device,
        dtype=reader.dtype,
        max_tokens=max(t // n for n, _, t in reader.sizes),
    )
    result = {}
    target = weight(base)[targets(base) == 3].sum()
    n0 = len(base) + len(raw["common"])
    assert n0 == 5888
    for aug, arm in raw["arms"].items():
        additional = raw["common"] + arm
        rs = base + additional
        assert len(rs) == 7904
        q = np.vstack([orig, *[bank[clean(r["q"], "scope")] for r in additional]])
        x = torch.from_numpy(design("QL", q, measures(rs, "scope")))
        mu = x.mean(0)
        sd = x.std(0, correction=0)
        sd = torch.where(sd < 1e-4, torch.ones_like(sd), sd)
        z = (x - mu) / sd
        y = torch.tensor(targets(rs))
        clarify = (np.arange(len(rs)) < len(base)) & (y.numpy() == 3)
        arch = "split"
        w = weight(rs)
        prior = w[clarify].sum()
        w[clarify] *= target * (1 - prior) / (prior * (1 - target))
        w /= w.sum()
        assert abs(w[clarify].sum() - target) < 1e-8
        weights = torch.tensor(w * len(w), dtype=torch.float32)
        ix = {r["rid"]: i for i, r in enumerate(rs) if i >= n0}
        flip = []
        for f, j in product(range(48), range(2)):
            for style, a, b in [
                ("s0", "valid", "swap"),
                ("s1", "valid", "swap"),
                ("ref", "one", "two"),
            ]:
                left, right = [ix[f"aug/{f}/{style}/{v}/{j}"] for v in (a, b)]
                assert rs[left]["q"] == rs[right]["q"]
                flip.append((left, right))
        for coef, margin, seed in product((0, 1), (0, 0.25), SEEDS):
            key = "-".join(
                [aug, "inv" if coef else "free", "flip" if margin else "ce", str(seed)]
            )
            start = perf_counter()
            params, traces = fit(
                z, y, weights, n0, arch, seed, coef, margin, torch.tensor(flip)
            )
            elapsed = perf_counter() - start
            path = K / (key + ".npz")
            np.savez(path, u=mu.numpy(), s=sd.numpy(), **params)
            result[key] = dict(
                sha=sha(path),
                seconds=elapsed,
                width=z.shape[1],
                params=sum(v.size for v in params.values()),
                losses=traces,
                clarify=float(w[clarify].sum()),
                labels=Counter(r["execution"] for r in rs),
            )
        print(aug, len(result), flush=True)
    write(
        D / "fit.json", dict(design=sha(D / "design.json"), encoding=enc, models=result)
    )


if __name__ == "__main__":
    main()
