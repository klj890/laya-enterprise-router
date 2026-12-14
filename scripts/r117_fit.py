"""Frozen R92 plus a small residual. Fit only on designated old families."""

from itertools import product
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from r113_data import D, K, TAGS, get, write, read, sha, verify

MODES = ("legacy", "tail", "event", "semantic")
LOSS = ("ce", "direction", "hard")
SEEDS = (42, 17, 73)
MAIN = "event-direction-42"
FLIP = "good/revoke revoke/restore both/pick pick/cancel cancel/again choose/switch good/other good/field".split()
SAME = (
    "good/distract good/quote good/keep good/neg before/after live/live_revoked".split()
)


def matrix(data, mode):
    p = np.log(np.clip(data["p"], 1e-4, 1)).astype(np.float32)
    blocks = [p, data["legacy"]]
    if mode != "legacy":
        blocks.append(data[mode])
    return p, np.column_stack(blocks).astype(np.float32)


def net(d):
    return nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 4))


def paired_loss(z, y, groups):
    j, k = [[TAGS.index(p.split("/")[i]) for p in groups] for i in range(2)]
    a, b = z[:, j], z[:, k]
    if groups == SAME:
        return ((a.softmax(-1) - b.softmax(-1)) ** 2).sum(-1).mean()
    delta = a - b
    diff = (delta.gather(2, y[:, j, None]) - delta.gather(2, y[:, k, None])).squeeze(-1)
    return F.softplus(2 - diff).mean()


def fit(x, logp, y, obj, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = net(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    history = []
    n = 96 * len(TAGS)
    for epoch in range(12):
        blocks = rng.permutation(96).reshape(12, 8)
        anchors = rng.permutation(len(x) - n).reshape(12, 320) + n
        metrics = []
        for families, base in zip(blocks, anchors, strict=True):
            ix = torch.from_numpy(
                np.r_[
                    (families[:, None] * len(TAGS) + np.arange(len(TAGS))).ravel(), base
                ]
            )
            z = logp[ix] + model(x[ix])
            t = y[ix]
            ce = F.cross_entropy(z, t)
            pairs = z[:232].view(8, 29, 4)
            targets = t[:232].view(8, 29)
            direction = paired_loss(pairs, targets, FLIP)
            hard = paired_loss(pairs, targets, SAME)
            loss = (
                ce
                + (0.35 * direction if obj != "ce" else 0)
                + (0.5 * hard if obj == "hard" else 0)
            )
            optimizer.zero_grad()
            loss.backward()
            g = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            metrics.append([float(j.detach()) for j in [loss, ce, direction, hard, g]])
        history.append(np.mean(metrics, axis=0).tolist())
    return model.eval(), history


def load_head(key, meta):
    p = K / (key + ".npz")
    assert sha(p) == meta["models"][key]["sha"]
    with np.load(p, allow_pickle=False) as data:
        d = dict(data)
    u = d.pop("mu")
    s = d.pop("std")
    m = net(len(u))
    m.load_state_dict({k: torch.tensor(v) for k, v in d.items()})
    return u, s, m.eval()


@torch.inference_mode()
def predict(head, logp, x):
    u, s, m = head
    residual = m(torch.from_numpy(np.clip((x - u) / s, -5, 5)))
    return (torch.from_numpy(logp) + residual).softmax(1).numpy()


def main():
    torch.set_num_threads(2)
    verify("train")
    rows = get(D / "train.gz")
    assert (
        len(rows) == 6624 and [r["tag"] for r in rows] == TAGS * 96 + ["anchor"] * 3840
    )
    assert sha(K / "train.npz") == read(D / "train-encode.json")["sha"]
    with np.load(K / "train.npz", allow_pickle=False) as z:
        data = dict(z)
    y = torch.tensor(["RDTC".index(r["y"]) for r in rows])
    result = {}
    for mode in MODES:
        p, z = matrix(data, mode)
        u = z.mean(0)
        s = np.maximum(z.std(0), 0.05)
        x = torch.from_numpy(np.clip((z - u) / s, -5, 5))
        for obj, seed in product(LOSS, SEEDS):
            key = f"{mode}-{obj}-{seed}"
            start = time.perf_counter()
            model, history = fit(x, torch.from_numpy(p), y, obj, seed)
            path = K / (key + ".npz")
            np.savez(
                path,
                mu=u,
                std=s,
                **{k: v.numpy() for k, v in model.state_dict().items()},
            )
            result[key] = dict(
                sha=sha(path),
                seconds=time.perf_counter() - start,
                parameters=sum(v.numel() for v in model.parameters()),
                steps=144,
                width=x.shape[1],
                epochs=history,
            )
            print(
                key,
                round(result[key]["seconds"], 2),
                round(history[-1][0], 5),
                flush=True,
            )
    write(
        D / "fit.json",
        dict(
            design=sha(D / "design.json"),
            input=sha(D / "train-encode.json"),
            torch=str(torch.__version__),
            rows=len(rows),
            columns=["loss", "ce", "direction", "hard", "pre_clip_grad"],
            models=result,
        ),
    )


if __name__ == "__main__":
    main()
