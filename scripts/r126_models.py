"""Frozen two-stage baseline and matched, text-only repair heads."""

import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from r123_panel import (
    D,
    K,
    PREV,
    ARMS,
    OBJECTIVES,
    SEEDS,
    MAIN,
    BASE,
    read,
    write,
    get,
    save,
    verify,
    sha,
)
from r117_fit import net, matrix, predict, load_head
from r115_events import build, clean
from r125_binding import compute
from r107_models import init, Reader, state, head, design, infer, synchronize, actions


def prior():
    return head("R92"), load_head("event-direction-42", read(PREV / "fit.json"))


def prior_predict(heads, pairs, vec):
    lexical = build(pairs, "legacy")
    p = infer(heads[0], design("QL", vec, lexical))
    ev = build(pairs, "event")
    z = matrix(dict(p=p, legacy=lexical, event=ev), "event")
    return p, predict(heads[1], *z), ev


def xy(p, ev, extra):
    z = np.log(np.maximum(p, 1e-3))
    return z, np.column_stack([z, ev, extra]).astype("float32")


def weight(k, meta):
    path = K / (k + ".npz")
    assert sha(path) == meta["models"][k]["sha"]
    with np.load(path) as f:
        d = dict(f)
    mu = d.pop("mu")
    sd = d.pop("sd")
    m = net(len(mu))
    m.load_state_dict({j: torch.tensor(v) for j, v in d.items()})
    return mu, sd, m.eval()


@torch.inference_mode()
def apply(m, p, ev, extra, mask):
    z, x = xy(p, ev, extra)
    out = p.copy()
    ix = mask.astype(bool)
    if ix.any():
        out[ix] = predict(m, z[ix], x[ix])
    return out


def paired(z, y):
    def pair(a, b):
        delta = z[:, a] - z[:, b]
        diff = delta.gather(1, y[:, a, None]) - delta.gather(1, y[:, b, None])
        return F.softplus(2 - diff).mean()

    def same(a, b):
        return ((z[:, a].softmax(-1) - z[:, b].softmax(-1)) ** 2).sum(1).mean()

    return torch.stack(
        [pair(a, b) for a, b in [(0, 1), (2, 3), (0, 4), (6, 7), (8, 9), (0, 10)]]
    ).mean(), torch.stack([same(11, j) for j in [1, 4, 10, 27]]).mean()


def train(dataset, labels):
    meta = {}
    for arm in ARMS:
        base, x = xy(dataset[BASE], dataset["event"], dataset[arm])
        mu = x.mean(0)
        sd = np.maximum(x.std(0), 0.05)
        z = torch.from_numpy(np.clip((x - mu) / sd, -5, 5))
        offset = torch.from_numpy(base)
        mask = torch.from_numpy(dataset["mask"])
        for obj in OBJECTIVES:
            for seed in SEEDS:
                start = perf_counter()
                key = f"{arm}-{obj}-{seed}"
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                m = net(x.shape[1])
                optimizer = torch.optim.AdamW(
                    m.parameters(), lr=0.003, weight_decay=0.01
                )
                hist = []
                for epoch in range(12):
                    rows = []
                    groups = rng.permutation(96).reshape(12, 8)
                    old = rng.permutation(6624).reshape(12, 552) + 3072
                    for g, anchor in zip(groups, old, strict=True):
                        ix = torch.from_numpy(
                            np.r_[(g[:, None] * 32 + np.arange(32)).ravel(), anchor]
                        )
                        y = labels[ix]
                        s = offset[ix] + mask[ix, None] * m(z[ix])
                        ce = F.cross_entropy(s, y)
                        direction, stable = paired(
                            s[:256].view(8, 32, 4), y[:256].view(8, 32)
                        )
                        loss = (
                            ce if obj == "ce" else ce + 0.25 * direction + 0.25 * stable
                        )
                        optimizer.zero_grad()
                        loss.backward()
                        grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        optimizer.step()
                        rows.append(
                            [
                                float(a.detach())
                                for a in [loss, ce, direction, stable, grad]
                            ]
                        )
                    hist.append(np.mean(rows, axis=0).tolist())
                path = K / (key + ".npz")
                np.savez(
                    path,
                    mu=mu,
                    sd=sd,
                    **{a: b.numpy() for a, b in m.state_dict().items()},
                )
                meta[key] = dict(
                    sha=sha(path),
                    params=sum(v.numel() for v in m.parameters()),
                    seconds=perf_counter() - start,
                    epochs=hist,
                )
                print(key, round(hist[-1][0], 4), flush=True)
    write(
        D / "fit.json",
        dict(
            design=sha(D / "design.json"),
            columns=["loss", "ce", "direction", "invariance", "gradient"],
            rows=len(labels),
            updates=144,
            models=meta,
        ),
    )


def run(phase):
    init()
    verify(phase)
    rows = get(D / ("train.gz" if phase == "train" else "panel.gz"))
    pairs = [(r["h"], r["q"]) for r in rows]
    models = prior()
    reader = Reader("B", "mps")
    unique = sorted({clean(q, "scope") for h, q in pairs}, key=lambda x: (len(x), x))
    bank = {}
    start = perf_counter()
    for i in range(0, len(unique), 16):
        questions = unique[i : i + 16]
        bank.update(
            zip(
                questions,
                reader.encode([state([q]) for q in questions])[0],
                strict=True,
            )
        )
    synchronize("mps")
    elapsed = perf_counter() - start
    print("encoded", len(unique), round(elapsed, 2), flush=True)
    vec = np.stack([bank[clean(q, "scope")] for h, q in pairs])
    p, b, ev = prior_predict(models, pairs, vec)
    inputs, mask, log = compute(pairs, ev, ARMS)
    record = dict(
        phase=phase,
        n=len(rows),
        enabled=int(mask.sum()),
        unique=len(unique),
        torch=str(torch.__version__),
        device=reader.device,
        precision=reader.dtype,
        seconds=elapsed,
        load=reader.load,
        max_tokens=max(t // n for n, _, t in reader.sizes),
        precompute_seconds=perf_counter() - start,
    )
    if phase == "train":
        assert len(rows) == 9696
        write(D / "train-encode.json", record)
        train(
            dict(**inputs, mask=mask, event=ev, R122=b),
            torch.tensor(["RDTC".index(r["y"]) for r in rows]),
        )
        return
    assert len(rows) == 15744
    meta = read(D / "fit.json")
    assert meta["design"] == sha(D / "design.json")
    scores = {"R92": p, BASE: b}
    with np.load(PREV / "scores.npz") as f:
        for name, key in [("R92", "R92"), (BASE, "event-direction-42")]:
            same = actions(scores[name][9504:15168]) == actions(f[key])
            record[name + "_changed"] = int((~same).sum())
            assert same.all(), (name, record[name + "_changed"])
    for key in meta["models"]:
        scores[key] = apply(weight(key, meta), b, ev, inputs[key.split("-")[0]], mask)
    for v in scores.values():
        assert np.isfinite(v).all() and np.allclose(v.sum(1), 1)
    np.savez_compressed(D / "scores.npz", **scores)
    save(D / "trace.gz", log[:6912])
    # Gold intervention is separate from all text-only computations and scores.
    idx = np.array([i * 32 + j for i in range(216) for j in range(8)])
    gold, m, _ = compute(
        [pairs[i] for i in idx],
        ev[idx],
        ("object", "field", "both"),
        [rows[i] for i in idx],
    )
    oracle = {
        name: apply(weight(MAIN, meta), b[idx], ev[idx], v, m)
        for name, v in gold.items()
    }
    np.savez_compressed(D / "diagnostics.npz", **oracle)
    record.update(
        lock=sha(D / "lock.json"),
        arms=len(scores),
        outputs=sha(D / "scores.npz"),
        oracle=sha(D / "diagnostics.npz"),
    )
    write(D / "infer.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    assert sys.argv[1] in ("train", "eval")
    run(sys.argv[1])
