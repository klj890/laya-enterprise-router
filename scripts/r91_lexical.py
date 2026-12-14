"""Post hoc, fit-only lexical substitution and frozen replay."""

import sys
from collections import Counter
import numpy as np
from r84_role import D, K, ROOT, load, read, write, sha, NEW, W
from r87_features import clean, measures, IDENT
from r91_eval import evaluate, regress, totals
from r52_evaluate import SEEDS


def neutral(r):
    if "/ref/" in r["rid"]:
        return r
    marker = "业务记录" if r["execution"] == "live_tool" else "规程"
    assert marker in r["q"]
    return dict(r, q=r["q"].replace(marker, "条目", 1))


def count(rows):
    counts = Counter()
    for r in rows:
        q = clean(r["q"], "scope")
        a = set(IDENT.findall(q))
        b = set(IDENT.findall(r["h"]))
        status = "match" if a & b else "mismatch" if a and b else "other"
        prefix = "业务记录" if "业务记录" in q else "规程" if "规程" in q else "other"
        counts["/".join((r["execution"], status, prefix))] += 1
    return counts


def fit_only():
    from r88_fit import M, derive, targets, weight, fit, Reader, state, torch, design

    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    for path, h in read(D / "design.json").items():
        assert sha(ROOT / path) == h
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
    raw = read(D / "extra.json")
    altered = list(map(neutral, raw["roles"]))
    assert sum(a != b for a, b in zip(raw["roles"], altered)) == 1728
    reader = Reader("B", "mps")
    qs = sorted(
        {clean(r["q"], "scope") for v in raw.values() for r in v},
        key=lambda s: (len(s), s),
    )
    changed = sorted(
        {clean(r["q"], "scope") for r in altered} - set(qs), key=lambda s: (len(s), s)
    )
    bank = {}
    for items in (qs, changed):
        for j in range(0, len(items), 16):
            block = items[j : j + 16]
            bank.update(
                zip(block, reader.encode([state([s]) for s in block])[0], strict=True)
            )
    extra = raw["common"] + altered
    rs = base + extra
    q = np.vstack([orig, *[bank[clean(r["q"], "scope")] for r in extra]])
    x = torch.from_numpy(design("QL", q, measures(rs, "scope")))
    mu = x.mean(0)
    sd = x.std(0, correction=0)
    sd = torch.where(sd < 1e-4, torch.ones_like(sd), sd)
    z = (x - mu) / sd
    y = torch.tensor(targets(rs))
    mask = (np.arange(len(rs)) < len(base)) & (y.numpy() == 3)
    w = weight(rs)
    prior = w[mask].sum()
    target = weight(base)[targets(base) == 3].sum()
    w[mask] *= target * (1 - prior) / (prior * (1 - target))
    w /= w.sum()
    out = {}
    for seed in SEEDS:
        params, traces = fit(
            z, y, torch.tensor(w * len(w), dtype=torch.float32), 5888, "split", seed, 1
        )
        path = K / f"neutral-{seed}.npz"
        np.savez(path, u=mu.numpy(), s=sd.numpy(), **params)
        out[seed] = dict(losses=traces, sha=sha(path))
    write(
        D / "lex-fit.json",
        dict(
            arms=out,
            changed=len(changed),
            plan=sha(ROOT / "docs/plans/r91-lexical.md"),
            old=count(base),
            common=count(raw["common"]),
            extra=count(raw["roles"]),
            device=reader.device,
            dtype=reader.dtype,
        ),
    )


def replay():
    from r89_infer import Reader, state, torch, design, model, infer, verify

    torch.set_num_threads(2)
    verify()
    data = load()
    reader = Reader("B", "mps")
    qs = sorted(
        {
            clean(r["q"], m)
            for rs in data.values()
            for r in rs
            for m in ("legacy", "scope", "erase")
        },
        key=lambda s: (len(s), s),
    )
    bank = {}
    for j in range(0, len(qs), 16):
        b = qs[j : j + 16]
        bank.update(zip(b, reader.encode([state([s]) for s in b])[0], strict=True))
    out = {}
    for part in ("role", "regression"):
        rows = data[part]
        q = np.stack([bank[clean(r["q"], "scope")] for r in rows])
        z = design("QL", q, measures(rows, "scope"))
        for seed in SEEDS:
            path = K / f"neutral-{seed}.npz"
            assert sha(path) == read(D / "lex-fit.json")["arms"][str(seed)]["sha"]
            with np.load(path) as f:
                params = dict(f)
            u = params.pop("u")
            sd = params.pop("s")
            net = model(len(u), "split")
            net.load_state_dict({k: torch.tensor(v) for k, v in params.items()})
            out[f"{part}-{seed}"] = infer(("chain", u, sd, net.eval()), z)
    np.savez_compressed(D / "lex-p.npz", **out)


def score():
    data = load()
    report = read(D / "lex-fit.json")
    assert report["plan"] == sha(ROOT / "docs/plans/r91-lexical.md")
    info = dict(
        bare=count([r for r in data["role"] if r["form"] == "bare"]), overlay={}
    )
    with np.load(D / "lex-p.npz") as f:
        for seed in SEEDS:
            v = totals(evaluate(data["role"], f[f"role-{seed}"]))
            reg, _ = regress(data["regression"], f[f"regression-{seed}"])
            info["overlay"][NEW[:-2] + str(seed)] = dict(role=v, reg=reg)
    write(D / "lex.json", info)


if __name__ == "__main__":
    if sys.argv[1:] == ["--fit"]:
        fit_only()
    else:
        if sys.argv[1:] == ["--infer"]:
            replay()
        score()
