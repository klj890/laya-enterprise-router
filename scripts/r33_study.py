"""Train-only family cross-fitting for R32 controls and R33 readouts. No development access."""

import random
import sys
import math
from time import perf_counter
from collections import Counter
import torch
from torch import nn
import numpy as np
from r31_coverage import LABELS, EV, read, save, group, sha, require, digest
from r32_quality import linked
from r32_vectors import CACHE, CONTROL, load, TRAIN

MODELS = EV / "r33-models"
ARMS = ("M0", "M1", "M1half", "M2")
SEEDS = (42, 17, 73)


def features(x, present, arm):
    q, j = x[:, 0], x[:, 1]
    parts = [q, j, present[:, None]]
    if arm != "M0":
        parts.extend([q * j, (q - j).abs()])
    return torch.cat(parts, dim=1)


def network(n, arm):
    h = 16 if arm == "M1half" else 32
    return nn.Sequential(nn.Linear(n, h), nn.GELU(), nn.Linear(h, 8))


def weights(rows):
    counts = Counter(r["request"] for r in rows)
    return torch.tensor([1 / counts[r["request"]] for r in rows], dtype=torch.float32)


def loss(logits, y, aux, lam):
    observed = aux >= 0
    ce = nn.functional.cross_entropy(logits[:, :3], y, reduction="none")
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits[:, 3:], aux.clamp_min(0), reduction="none"
    )
    return ce + lam * (observed * bce).sum(1) / observed.sum(1).clamp_min(1)


def fit(x, rows, ids, arm, seed):
    start = perf_counter()
    tr = [rows[i] for i in ids]
    require(all(r["split"] == "train" for r in tr), "non-train")
    torch.manual_seed(seed)
    a = x[ids]
    sd, mu = torch.std_mean(a, dim=0, correction=0)
    sd.clamp_min_(0.0001)
    a = (a - mu) / sd
    w = weights(tr)
    w /= w.mean()
    y = torch.tensor([LABELS.index(r["action"]) for r in tr])
    aux = torch.tensor(
        [[v if v is not None else -1 for v in r["aux"]] for r in tr],
        dtype=torch.float32,
    )
    model = network(a.size(1), arm)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    for _ in range(8):
        total = 0
        for ix in torch.randperm(len(ids)).split(128):
            opt.zero_grad(set_to_none=True)
            obj = (
                w[ix] * loss(model(a[ix]), y[ix], aux[ix], float(arm == "M2"))
            ).mean()
            obj.backward()
            opt.step()
            total += float(obj.detach()) * len(ix)
        history.append(total / len(ids))
    require(all(math.isfinite(z) for z in history), "nonfinite fit")
    return (mu, sd, model.eval()), dict(
        actions=len(ids),
        requests=len(set(r["request"] for r in tr)),
        loss=history,
        parameters=sum(p.numel() for p in model.parameters()),
        seconds=perf_counter() - start,
    )


def dump(head, arm):
    mu, sd, model = head
    fn = CACHE / (arm + ".npz")
    np.savez(
        fn,
        mu=mu.numpy(),
        sd=sd.numpy(),
        **{k: v.numpy() for k, v in model.state_dict().items()},
    )
    return sha(fn)


def restore(arm):
    path = CACHE / (arm + ".npz")
    with np.load(path, allow_pickle=False) as state:
        mu, sd = torch.from_numpy(state["mu"]), torch.from_numpy(state["sd"])
        net = network(len(mu), arm)
        net.load_state_dict({k: torch.from_numpy(state[k]) for k in net.state_dict()})
    return mu, sd, net.eval()


@torch.inference_mode()
def predict(head, x):
    mu, sd, model = head
    z = model((x - mu) / sd)
    return torch.cat([z[:, :3].softmax(1), z[:, 3:].sigmoid()], dim=1)


def score(p, rows):
    w = weights(rows).double()
    w /= w.sum()
    y = torch.tensor([LABELS.index(r["action"]) for r in rows])
    truth = p[torch.arange(len(y)), y].double()
    hit = p[:, :3].argmax(1) == y
    g = group(range(len(rows)), lambda i: rows[i]["request"])
    return dict(
        nll=float(-w @ truth.clamp_min(1e-30).log()),
        request_equal_accuracy=float(w @ hit.double()),
        correct=int(hit.sum()),
        total=len(y),
        exact=sum(int(hit[v].all()) for v in g.values()),
        requests=len(g),
    )


def arrange(rows):
    comp = linked(rows)
    units = group(range(len(rows)), lambda i: comp[rows[i]["family"]])
    splits = {}
    for source, keys in group(
        sorted(units), lambda k: rows[units[k][0]]["source"]
    ).items():
        random.Random("42-" + source).shuffle(keys)
        splits.update({k: i % 4 for i, k in enumerate(keys)})
    return comp, units, splits


def richness(xs):
    variants = group(xs, lambda r: r["q"])
    return [
        sum(len({r["action"] for r in v}) > 1 for v in variants.values()),
        len({tuple(r["aux"]) for r in xs}),
        len({r["h"] for r in xs}),
    ]


def allocation(rows, units, split, fold, seed):
    rng = random.Random(seed + fold * 1000)
    tr = [k for k in sorted(units) if split[k] != fold]
    old = [k for k in tr if rows[units[k][0]]["source"] != "new"]
    new = [k for k in tr if rows[units[k][0]]["source"] == "new"]

    def signature(k):
        xs = [rows[i] for i in units[k]]
        return tuple(sorted((r["domain"], r["action"]) for r in xs)), len(
            {r["request"] for r in xs}
        )

    def merit(k):
        return richness([rows[i] for i in units[k]])

    rng.shuffle(new)
    selected = {
        "base": old,
        "quarter": old + new[: len(new) // 4],
        "half": old + new[: len(new) // 2],
        "full": old + new,
    }
    for name, pool, base in [("old", old, []), ("new", new, old)]:
        random_set, rich_set = [], []
        for keys in group(pool, signature).values():
            keys = keys.copy()
            rng.shuffle(keys)
            for a, b in zip(keys[::2], keys[1::2]):
                random_set.append(a)
                rich_set.append(max((a, b), key=merit))
        if random_set:
            require(
                Counter(map(signature, random_set))
                == Counter(map(signature, rich_set)),
                "unmatched",
            )
            selected[name + "_random"] = base + random_set
            selected[name + "_rich"] = base + rich_set
    # V2 singletons against V3 short triplets with identical domain and action mass.
    v2 = [k for k in old if rows[units[k][0]]["source"] == "data-v2"]
    v3 = [k for k in old if rows[units[k][0]]["source"] == "data-v3"]
    rng.shuffle(v2)
    rng.shuffle(v3)
    by = group(v2, lambda k: (rows[units[k][0]]["domain"], rows[units[k][0]]["action"]))
    small, matched = [], []
    for k in v3:
        keys, _ = signature(k)
        if len(set(keys)) == 3 and all(by[key] for key in keys):
            small.extend(by[key].pop() for key in keys)
            matched.append(k)
    if matched:
        selected.update(v2_matched=small, v3_matched=matched, v3_expanded=v3)
    return selected


def main(stage):
    torch.set_num_threads(2)
    require(stage in ("controls", "models"), stage)
    require(
        read(CONTROL / "quality.json")["sha"]["requests.jsonlr32-training"]
        == sha(TRAIN),
        "data changed",
    )
    old, x = load("old")
    new, u = load("new")
    rows = old + new
    require(all(r["split"] == "train" for r in rows), "training only")
    comp, units, split = arrange(rows)
    data = torch.from_numpy(np.concatenate([x, u]))
    present = torch.tensor([float(bool(r["h"])) for r in rows])
    info = dict(
        code=sha(__file__),
        torch=str(torch.__version__),
        precision="CPU FP32",
        order=LABELS,
        rows=digest(rows),
        components=comp,
        fold=split,
        ids=[r["id"] for r in rows],
        runs={},
    )
    output = CONTROL if stage == "controls" else MODELS
    runs = {}
    for arm in ["M0"] if stage == "controls" else ARMS:
        z = features(data, present, arm)
        for seed in SEEDS if stage == "controls" else (42,):
            trials = {}
            for f in range(4):
                held = sorted(i for k, v in units.items() if split[k] == f for i in v)
                plans = allocation(rows, units, split, f, seed)
                for name, groups in plans.items():
                    if stage == "models" and name != "full":
                        continue
                    idx = sorted(i for k in groups for i in units[k])
                    require(
                        not set(idx) & set(held) and len(idx) == len(set(idx)),
                        "overlap",
                    )
                    trial = f"{arm}_{seed}_{name}"
                    if trial not in trials:
                        trials[trial] = (torch.full((len(rows), 8), torch.nan), [])
                    out, log = trials[trial]
                    head, record = fit(z, rows, idx, arm, seed)
                    start = perf_counter()
                    out[held] = predict(head, z[held])
                    record.update(
                        fold=f,
                        held=len(held),
                        inference_s=perf_counter() - start,
                        groups=groups,
                        richness=np.sum(
                            [richness([rows[i] for i in units[k]]) for k in groups],
                            axis=0,
                        ).tolist(),
                    )
                    log.append(record)
                print(arm, seed, f, "complete", flush=True)
            for trial, (out, log) in trials.items():
                require(torch.isfinite(out).all() and len(log) == 4, "bad folds")
                info["runs"][trial] = dict(
                    metrics=score(out, rows),
                    old=score(out[: len(old)], old),
                    new=score(out[len(old) :], new),
                    folds=log,
                )
                runs[trial] = out.numpy()
                print(
                    trial, round(info["runs"][trial]["metrics"]["nll"], 5), flush=True
                )
        if stage == "models":
            head, record = fit(z, rows, list(range(len(rows))), arm, 42)
            record["sha"] = dump(head, arm)
            require(
                torch.equal(predict(restore(arm), z), predict(head, z)),
                "reload changed predictions",
            )
            info.setdefault("full", {})[arm] = record
    if stage == "models":
        losses = {
            k: info["runs"][k + "_42_full"]["metrics"]["nll"]
            for k in ("M0", "M1", "M2")
        }
        info["winner"] = min(
            (k for k in losses if losses[k] - min(losses.values()) <= 1e-6),
            key=lambda k: info["full"][k]["parameters"],
        )
        print("Winner", info["winner"], losses)
        with np.load(CONTROL / "oof.npz", allow_pickle=False) as src:
            require(
                np.array_equal(src["M0_42_full"], runs["M0_42_full"]),
                "M0 repeat mismatch",
            )
    np.savez_compressed(output / "oof.npz", **runs)
    info["oof_sha"] = sha(output / "oof.npz")
    save(output / "fit.json", info)


if __name__ == "__main__":
    main(sys.argv[1])
