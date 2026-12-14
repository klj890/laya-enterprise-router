"""R43. Matched-budget arm fitting. Reads train only."""

from collections import Counter
import math
import random
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from r41_cases import (
    ROOT,
    EV,
    E,
    SEEDS,
    AXES,
    group,
    require,
    save,
    read,
    digest,
    sha,
    CACHE,
)
from r42_vectors import bank

R = EV / "r43"
ARMS = ("flat", "a", "m", "A", "M")


def make_x(rows, vs, hs):
    def one(r, h):
        q = r["q"]
        v = vs[(q,)]
        return np.concatenate(
            [
                v,
                vs[(h,)] if h else np.zeros_like(v),
                vs[(h, q)] if h else v,
                [float(bool(h))],
            ]
        )

    return torch.tensor(
        np.stack([one(r, h) for r, h in zip(rows, hs, strict=True)]),
        dtype=torch.float32,
    )


class Judge(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.base = nn.Sequential(nn.Linear(2305, 32), nn.GELU(), nn.Linear(32, 10))
        self.q = nn.Linear(768, 8, bias=False)
        self.h = nn.Linear(768, 8, bias=False)

    def forward(self, x):
        z = self.base(x)
        left, r = self.q(x[:, :768]), self.h(x[:, 768:1536])
        inter = (
            left * r
            if self.arm in ("m", "M")
            else (torch.tanh(left) + torch.tanh(r)) / math.sqrt(2)
        ).sum(1) / math.sqrt(8)
        if self.arm == "flat":
            logits = z[:, :4] + torch.stack(
                [0 * inter, inter, 0 * inter, 0 * inter], dim=1
            )
            return F.log_softmax(logits, dim=1), z[:, 4:]
        u, t, a = z[:, 0], z[:, 1], z[:, 2] + inter
        # Match r41_cases.E = retrieve, direct, live_tool, clarify
        clear = F.logsigmoid(-u)
        doc = clear + F.logsigmoid(-t)
        return torch.stack(
            [
                doc + F.logsigmoid(-a),
                doc + F.logsigmoid(a),
                clear + F.logsigmoid(t),
                F.logsigmoid(u),
            ],
            dim=1,
        ), z[:, 4:]


def targets(r):
    axis = r.get("axis")
    k = r["factor"]
    if k == "valid":
        return [1, 1, 1, 1, 0, 1]
    if k == "invalid":
        # order: object, field, scope, time, conflict, candidate value
        return [int(a != axis) if axis else -1 for a in AXES] + [0, 1]
    if k == "conflict":
        return [-1, -1, -1, -1, 1, 1]
    if k == "missing":
        return [-1, -1, -1, -1, -1, 0]
    return [-1] * 6


def partition(rows):
    def category(r):
        return (
            r["kind"] if r["kind"] in ("quad", "pressure") else "system",
            r["domain"] if r["kind"] != "pressure" else "*",
        )

    comps = group(range(len(rows)), lambda i: rows[i]["component"])
    folds = {}
    for name, cs in sorted(
        group(sorted(comps), lambda c: category(rows[comps[c][0]])).items()
    ):
        random.Random("4300" + str(name)).shuffle(cs)
        for j, c in enumerate(cs):
            folds[c] = j % 4
    return [folds[r["component"]] for r in rows]


def act(p):
    # Ties preserve external retrieve / skip / clarify and direct before live.
    a, b, c, d = map(float, p)
    k = max(range(3), key=[a, b + c, d].__getitem__)
    return ("retrieve", "direct" if b >= c else "live_tool", "clarify")[k]


def fit(x, rows, ix, arm, seed):
    begin = perf_counter()
    tr = [rows[i] for i in ix]
    require(all(r["split"] == "train" for r in tr), "non-train")
    torch.manual_seed(seed)
    z = x[ix]
    sd, mu = torch.std_mean(z, dim=0, correction=0)
    sd.clamp_min_(1e-4)
    z = (z - mu) / sd
    y = torch.tensor([E.index(r["execution"]) for r in tr])
    aux = torch.tensor([targets(r) for r in tr], dtype=torch.float32)
    counts = Counter(r["request"] for r in tr)
    w = torch.tensor([1 / counts[r["request"]] for r in tr])
    w /= w.mean()
    model = Judge(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    for _ in range(8):
        mean = nll = 0.0
        for idx in torch.randperm(len(tr)).split(128):
            opt.zero_grad(set_to_none=True)
            lp, logits = model(z[idx])
            ce = -lp[torch.arange(len(idx)), y[idx]]
            loss = ce
            if arm in ("A", "M"):
                mask = aux[idx] >= 0
                bce = F.binary_cross_entropy_with_logits(
                    logits, aux[idx].clamp_min(0), reduction="none"
                )
                loss = ce + 0.2 * (mask * bce).sum(1) / mask.sum(1).clamp_min(1)
            obj = (loss * w[idx]).mean()
            obj.backward()
            opt.step()
            mean += float(obj.detach()) * len(idx)
            nll += float((ce.detach() * w[idx]).sum())
        history.append([mean / len(tr), nll / len(tr)])
    return (mu, sd, model.eval()), dict(
        seed=seed,
        arm=arm,
        steps=8 * math.ceil(len(ix) / 128),
        rows=len(tr),
        requests=len(counts),
        loss_nll=history,
        seconds=perf_counter() - begin,
        params=sum(p.numel() for p in model.parameters()),
    )


def stem(k):
    return "plain-" + k if k.startswith(("a", "m")) else k


def store(h, k):
    path = CACHE / (stem(k) + ".npz")
    mu, sd, net = h
    np.savez(
        path,
        mu=mu.numpy(),
        sd=sd.numpy(),
        **{k: p.numpy() for k, p in net.state_dict().items()},
    )
    return sha(path)


def restore(k):
    path = CACHE / (stem(k) + ".npz")
    rec = read(R / "fit.json")["fits"][k]
    require(sha(path) == rec["sha"], "weights")
    net = Judge(rec["arm"])
    with np.load(path, allow_pickle=False) as src:
        net.load_state_dict({k: torch.from_numpy(src[k]) for k in net.state_dict()})
        return torch.from_numpy(src["mu"]), torch.from_numpy(src["sd"]), net.eval()


@torch.inference_mode()
def predict(h, x):
    mu, sd, net = h
    p = net((x - mu) / sd)[0].exp()
    require(
        torch.isfinite(p).all() and torch.max(abs(p.sum(1) - 1)) < 1e-5,
        "bad probability",
    )
    return p.numpy()


def main():
    torch.set_num_threads(2)
    require(not (R / "fit.json").exists(), "exists")
    require(
        all(sha(ROOT / f) == v for f, v in read(EV / "r41/lock.json").items()),
        "training archive",
    )
    rows, bank_ = bank("train")
    x = make_x(rows, bank_, [r["h"] for r in rows])
    folds = partition(rows)
    for field in ("family", "component", "request", "q"):
        require(
            all(
                len({folds[i] for i in v}) == 1
                for v in group(range(len(rows)), lambda i: rows[i][field]).values()
            ),
            field,
        )
    records = {}
    allids = list(range(len(rows)))
    for arm in ARMS:
        for seed in SEEDS:
            key = arm + str(seed)
            oof = np.full((len(rows), 4), np.nan)
            logs = []
            for j in range(4):
                tr = [i for i, f in enumerate(folds) if f != j]
                te = [i for i, f in enumerate(folds) if f == j]
                net, log = fit(x, rows, tr, arm, seed)
                oof[te] = predict(net, x[te])
                logs.append(log)
            require(np.isfinite(oof).all(), "fold coverage")
            h, record = fit(x, rows, allids, arm, seed)
            valid = [act(p) == r["execution"] for p, r in zip(oof, rows, strict=True)]
            g = group(allids, lambda i: rows[i]["request"])
            ll = [
                -math.log(max(1e-30, p[E.index(r["execution"])]))
                for p, r in zip(oof, rows, strict=True)
            ]
            path = R / (stem(key) + "-oof.npy")
            np.save(path, oof)
            records[key] = dict(
                record,
                sha=store(h, key),
                folds=logs,
                oof_sha=sha(path),
                oof_correct=sum(valid),
                oof_exact=sum(all(valid[i] for i in v) for v in g.values()),
                oof_nll=float(
                    np.mean([np.mean([ll[i] for i in v]) for v in g.values()])
                ),
            )
            if arm in ("A", "M"):
                h, rec = fit(
                    x, rows, [i for i, f in enumerate(folds) if f == 0], arm, seed
                )
                records["quarter" + key] = dict(rec, sha=store(h, "quarter" + key))
            print(key, sum(valid), flush=True)
    save(
        R / "fit.json",
        dict(
            code=sha(__file__),
            rows=digest(rows),
            fits=records,
            assignments={r["family"]: f for r, f in zip(rows, folds)},
            threads=torch.get_num_threads(),
            device="CPU FP32",
            torch=str(torch.__version__),
        ),
    )


if __name__ == "__main__":
    main()
