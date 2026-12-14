"""Independent segment scores. Fit thresholds on out-of-fold predictions only."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np
import torch
from r41_cases import EV, DIR, read, save, sha, digest, require, norm
from r42_vectors import bank, vectorize, load_bank, wanted
from r43_heads import partition
from r32_vectors import model

R = EV / "r44"


def pair_feature(q, h, v):
    a, b = norm(q), norm(h)
    features = [float(v[(q,)] @ v[(h,)]), len(a) / 50, len(b) / 100]
    for size in (1, 2, 3, 4):
        x = {a[j : j + size] for j in range(len(a) - size + 1)}
        y = {b[j : j + size] for j in range(len(b) - size + 1)}
        both = len(x & y)
        features.extend([both / max(1, len(x)), both / max(1, len(y)), both / 10])
    return features


def candidates(rows, v):
    return [[pair_feature(r["q"], h, v) for h in r["frags"]] for r in rows]


def fit(rows, features, ids):
    require(all(rows[i]["split"] == "train" for i in ids), "non-train")
    xs = []
    ys = []
    for i in ids:
        g = set().union(*rows[i]["sets"])
        for j, x in enumerate(features[i]):
            xs.append(x)
            ys.append(float(j in g))
    x = torch.tensor(xs)
    y = torch.tensor(ys)
    torch.manual_seed(42)
    net = torch.nn.Linear(x.size(1), 1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.04, weight_decay=0.01)
    loss = []
    for _ in range(10):
        total = 0.0
        for ix in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            obj = torch.nn.functional.binary_cross_entropy_with_logits(
                net(x[ix]).flatten(), y[ix]
            )
            obj.backward()
            opt.step()
            total += float(obj.detach()) * len(ix)
        loss.append(total / len(y))
    return dict(
        w=net.weight.detach().flatten().tolist(),
        b=float(net.bias.detach().item()),
        loss=loss,
        n=len(ys),
        positive=int(sum(ys)),
    )


def probs(m, x):
    if not x:
        return []
    z = np.asarray(x) @ np.asarray(m["w"]) + m["b"]
    return (1 / (1 + np.exp(-z))).tolist()


def choose(scores, t, limit):
    return sorted(
        [
            j
            for j in sorted(range(len(scores)), key=lambda j: -scores[j])
            if scores[j] >= t
        ][:limit]
    )


def accuracy(rows, sets):
    c = Counter()
    for r, sel in zip(rows, sets, strict=True):
        c["n"] += 1
        c["exact"] += int(any(set(g) == set(sel) for g in r["sets"]))
        c["selected"] += len(sel)
        if not r["sets"][0]:
            c["empty"] += 1
            c["false"] += int(bool(sel))
        else:
            c["positive"] += 1
            c["covered"] += int(any(set(g) <= set(sel) for g in r["sets"]))
            c["wrong_only"] += int(
                bool(sel) and not set(sel).intersection(*[set().union(*r["sets"])])
            )
            c["miss"] += int(not sel)
    return c


def train():
    require(not (R / "selector.json").exists(), "exists")
    start = perf_counter()
    rows, v = bank("train")
    x = candidates(rows, v)
    folds = partition(rows)
    scores = [None] * len(rows)
    fits = []
    for j in range(4):
        m = fit(rows, x, [i for i, f in enumerate(folds) if f != j])
        fits.append(m)
        for i, f in enumerate(folds):
            if f == j:
                scores[i] = probs(m, x[i])
    study = {
        t: accuracy(rows, [choose(p, t, 2) for p in scores]) for t in (0.3, 0.5, 0.7)
    }
    best = max(study, key=lambda t: (study[t]["exact"], -study[t]["false"], t))
    m = fit(rows, x, list(range(len(rows))))
    save(R / "oof.json", dict(rows=digest(rows), scores=scores))
    save(
        R / "selector.json",
        dict(
            model=m,
            threshold=best,
            fold_models=fits,
            validation=study,
            code=sha(__file__),
            seconds=perf_counter() - start,
            oof=sha(R / "oof.json"),
        ),
    )
    print(best, study)


def infer(rows, v):
    clf = read(R / "selector.json")
    scores = [probs(clf["model"], x) for x in candidates(rows, v)]
    selected = {
        k: [choose(p, clf["threshold"], limit) for p in scores]
        for k, limit in [("S", 2), ("one", 1)]
    }
    hs = {
        k: [
            "\n".join(r["frags"][i] for i in sel)
            for r, sel in zip(rows, choices, strict=True)
        ]
        for k, choices in selected.items()
    }
    return hs, selected, scores


def build(s):
    if s in ("A", "B"):
        from r46_lock import verify

        verify()
    rows, v = bank(s)
    hs, sel, scores = infer(rows, v)
    extra = [k for k in wanted(rows, selected=hs) if k not in v]
    t = perf_counter()
    agent = model()
    agent.model.encoder.eval()
    vectorize(agent, extra, s, True, load_s=perf_counter() - t)
    save(
        DIR[s] / (s + "-selector.json"),
        dict(
            code=sha(__file__),
            selected=sel,
            scores=scores,
            selector=sha(R / "selector.json"),
        ),
    )


def complete(s):
    rows, v = bank(s)
    data = read(DIR[s] / (s + "-selector.json"))
    require(data["selector"] == sha(R / "selector.json"), "stale selector")
    hs = {
        k: [
            "\n".join(r["frags"][i] for i in sel)
            for r, sel in zip(rows, choices, strict=True)
        ]
        for k, choices in data["selected"].items()
    }
    extra = [k for k in wanted(rows, selected=hs) if k not in v]
    v.update(load_bank(s, extra, True))
    return rows, v, hs, data["selected"]


if __name__ == "__main__":
    torch.set_num_threads(2)
    for s in sys.argv[1:]:
        if s == "train":
            train()
        else:
            build(s)
