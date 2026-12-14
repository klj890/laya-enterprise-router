"""R37 training-only cross-fit. No development scores or validation input."""

from collections import Counter
from itertools import combinations, product
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
import r36_study as prev
import r33_study as base
from r31_coverage import read, save, sha, digest, require, group, LABELS, ROOT, EV

R = EV / "r37"
CACHE = ROOT / "checkpoints/r37-research"
PLAN = ROOT / "docs/plans/r37-paired-training.md"
SEEDS = base.SEEDS
ARMS = "CPKJR"


def data():
    old, x = prev.load("old")
    new, u = prev.load("new")
    add = prev.fresh("train")
    y = prev.vectors("replacements", add)
    ref = read(prev.R / "fit.json")
    rows, z, _ = prev.transfer(
        old + new, np.concatenate([x, u]), new, add, y, ref["slots"], "B"
    )
    require(
        digest(rows) == ref["methods"]["B"]["sha"]
        and all(r["split"] == "train" for r in rows),
        "training drift",
    )
    return rows, prev.design(z, rows)


def edges(rows):
    require(all(r["split"] == "train" for r in rows), "non-train")
    active = [i for i, r in enumerate(rows) if r["source"] == "R36"]
    result = []
    for ids in group(
        active, lambda i: (rows[i]["family"], rows[i]["id"].rsplit("#", 1)[1])
    ).values():
        require(len(ids) in (3, 6), "incomplete histories")
        for i, j in combinations(ids, 2):
            a, b = rows[i], rows[j]
            require(a["q"] == b["q"] and a["h"] != b["h"], "unmatched contrast")
            result.append((i, j, int(a["action"] != b["action"])))
    return result


def pair_cost(x, y, a, b, replay):
    if replay:
        return (
            F.cross_entropy(x, a, reduction="none")
            + F.cross_entropy(y, b, reduction="none")
        ) / 2
    ix = torch.arange(len(a))
    diff = x - y
    rank = F.softplus(1 - diff[ix, a] + diff[ix, b])
    stable = ((x.softmax(1) - y.softmax(1)) ** 2).sum(1)
    return torch.where(a != b, rank, stable)


def train(x, rows, ids, seed, sw, keep, replay=False):
    if sw == keep == 0:
        return base.fit(x, rows, ids, "M0", seed)
    start = perf_counter()
    tr = [rows[i] for i in ids]
    e = edges(tr)
    counts = Counter(k for i, j, k in e)
    require(counts[0] and counts[1], "missing category")
    pairs = torch.tensor([(i, j) for i, j, k in e])
    scale = torch.tensor(
        [(sw if k else keep) * len(ids) / counts[k] for _, _, k in e],
        dtype=torch.float32,
    )
    torch.manual_seed(seed)
    z = x[ids]
    sd, mu = torch.std_mean(z, dim=0, correction=0)
    sd.clamp_min_(0.0001)
    z = (z - mu) / sd
    w = base.weights(tr)
    w /= w.mean()
    y = torch.tensor([LABELS.index(r["action"]) for r in tr])
    net = base.network(z.size(1), "M0")
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    for epoch in range(8):
        total = ce = 0.0
        order = torch.randperm(len(ids))
        batch = torch.empty_like(order)
        batch[order] = torch.arange(len(ids)) // 128
        owner = batch[pairs[:, 0]]
        for k, ix in enumerate(order.split(128)):
            opt.zero_grad(set_to_none=True)
            main = (
                w[ix] * F.cross_entropy(net(z[ix])[:, :3], y[ix], reduction="none")
            ).mean()
            mask = owner == k
            i, j = pairs[mask].T
            logits = net(z[torch.cat([i, j])])[:, :3]
            loss = pair_cost(logits[: len(i)], logits[len(i) :], y[i], y[j], replay)
            obj = main + (loss * scale[mask]).sum() / len(ix)
            obj.backward()
            opt.step()
            total += float(obj.detach()) * len(ix)
            ce += float(main.detach()) * len(ix)
        history.append(dict(total=total / len(ids), ce=ce / len(ids)))
    return (mu, sd, net.eval()), dict(
        loss=history,
        seconds=perf_counter() - start,
        extra_rows=16 * len(e),
        pairs=counts,
        actions=len(ids),
        requests=len({r["request"] for r in tr}),
    )


def assess(p, rows, e):
    summary = base.score(p, rows)
    hits = [
        LABELS[i] == r["action"]
        for i, r in zip(p.argmax(1).tolist(), rows, strict=True)
    ]
    rates = []
    for mode in (1, 0):
        values = [hits[i] and hits[j] for i, j, k in e if k == mode]
        summary["switch" if mode else "keep_hits"] = [sum(values), len(values)]
        rates.append(sum(values) / len(values))
    summary["harmonic"] = 2 * rates[0] * rates[1] / sum(rates) if sum(rates) else 0
    return summary


def crossfit(rows, x):
    comp, units, by = base.arrange(rows)
    folds = [by[comp[r["family"]]] for r in rows]
    e = edges(rows)
    require(all(folds[i] == folds[j] for i, j, k in e), "cross-fold edge")
    candidates = []
    for sw, keep in [(0, 0), *product((0.05, 0.2), (0.1, 0.5))]:
        out = torch.full((len(rows), 3), float("nan"))
        runs = []
        for f in range(4):
            tr = [i for i, v in enumerate(folds) if v != f]
            te = [i for i, v in enumerate(folds) if v == f]
            h, log = train(x, rows, tr, 42, sw, keep)
            out[te] = base.predict(h, x[te])[:, :3]
            runs.append(log)
        require(torch.isfinite(out).all(), "incomplete predictions")
        stats = assess(out, rows, e)
        candidates.append(dict(sw=sw, keep=keep, runs=runs, **stats))
        print(sw, keep, stats, flush=True)
    best = min(
        candidates[1:], key=lambda r: (-r["harmonic"], r["nll"], r["sw"], r["keep"])
    )
    return dict(
        candidates=candidates,
        chosen=[best["sw"], best["keep"]],
        components=comp,
        fold=by,
        edge_count=Counter(k for i, j, k in e),
        edge_sha=digest(e),
    )


def head(key):
    path = CACHE / (key + ".npz")
    require(sha(path) == read(R / "fit.json")["runs"][key]["sha"], "head drift")
    with np.load(path, allow_pickle=False) as st:
        net = base.network(len(st["mu"]), "M0")
        net.load_state_dict({k: torch.from_numpy(st[k]) for k in net.state_dict()})
        return torch.from_numpy(st["mu"]), torch.from_numpy(st["sd"]), net.eval()


def main():
    torch.set_num_threads(2)
    require(
        not (R / "fit.json").exists() and not (R / "lock.json").exists(), "already fit"
    )
    rows, x = data()
    cv = crossfit(rows, x)
    save(R / "cv.json", cv)
    s, k = cv["chosen"]
    runs = {}
    for arm, (sw, keep) in zip(
        ARMS, [(0, 0), (s, 0), (0, k), (s, k), (s, k)], strict=True
    ):
        for seed in SEEDS:
            key = arm + str(seed)
            (mu, sd, net), log = train(
                x, rows, list(range(len(rows))), seed, sw, keep, arm == "R"
            )
            path = CACHE / (key + ".npz")
            np.savez(
                path,
                mu=mu.numpy(),
                sd=sd.numpy(),
                **{k: v.numpy() for k, v in net.state_dict().items()},
            )
            if arm == "C":
                require(
                    sha(path)
                    == read(prev.R / "fit.json")["fits"]["B" + str(seed)]["sha"],
                    "baseline mismatch",
                )
            runs[key] = dict(
                **log, sw=sw, keep=keep, replay=arm == "R", sha=sha(path), seed=seed
            )
        print(arm, flush=True)
    save(
        R / "fit.json",
        dict(
            rows=digest(rows),
            code=sha(__file__),
            plan=sha(PLAN),
            cv=sha(R / "cv.json"),
            runs=runs,
            device="CPU FP32",
            threads=torch.get_num_threads(),
        ),
    )


if __name__ == "__main__":
    main()
