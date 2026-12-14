"""Exploratory single-boolean intervention, never used for fitting."""

import re
from collections import Counter
import numpy as np
from r64_panel import D, ROOT, W, load, original, read, write, sha, group, OLD, NEW
from r53_features import CUES, design
from r52_evaluate import SEEDS, labels
from r52_audit import unpack


def cue(q):
    return bool(re.search(CUES[1], q.lower()))


def subset():
    data = load()
    return [r for r in data["fresh"] if original(r)] + [
        r for r in data["regression"] if r["kind"] == "system" and r["width"] == 8
    ]


def run():
    import torch
    from r69_infer import verify, models, Reader, state, infer, measures

    verify()
    torch.set_num_threads(2)
    heads = models()
    rows = subset()
    reader = Reader("B", "mps")
    qs = sorted({r["q"] for r in rows}, key=lambda q: (len(q), q))
    bank = {}
    for j in range(0, len(qs), 16):
        block = qs[j : j + 16]
        a = reader.encode([state([s]) for s in block])[0]
        bank.update(zip(block, a, strict=True))
    q = np.stack([bank[r["q"]] for r in rows])
    out = {}
    for seed in SEEDS:
        for k in (f"old-{seed}", f"new-111-0-8-{seed}"):
            mode, m = heads[k]
            f = measures(rows, mode)
            assert np.array_equal(f[:, 20], [cue(r["q"]) for r in rows])
            out[k] = infer(m, design("QL", q, f))
            f[:, 20] = 0
            out[k + "-off"] = infer(m, design("QL", q, f))
    np.savez_compressed(D / "cue-p.npz", **out)


def audit():
    from r71_score import probs

    data = load()
    train = [r for r in read(W / "train.json")["train"] if r["part"] == "fit"]
    records = {}
    for tag, g in [
        ("train", train),
        ("unique_q", list({r["q"]: r for r in train}.values())),
    ]:
        records[tag] = Counter(
            str(cue(r["q"])) + "-" + str(r["execution"] == "live_tool") for r in g
        )
    rows = subset()
    y = labels(rows)[0]
    match = np.array([cue(r["q"]) for r in rows])
    reg = np.arange(len(y)) >= 384
    groups = group(range(384), lambda i: rows[i]["family"])
    old_groups = group(range(384, len(y)), lambda i: rows[i]["family"])
    ref = {}
    for name in ("fresh", "regression"):
        keep = [
            i
            for i, r in enumerate(data[name])
            if (
                original(r)
                if name == "fresh"
                else r["kind"] == "system" and r["width"] == 8
            )
        ]
        ref[name] = {k: unpack(p)[keep] for k, p in probs(name).items()}
    records["triggered"] = [int(match[:384].sum()), int(match[384:].sum())]
    with np.load(D / "cue-p.npz", allow_pickle=False) as f:
        for k in f.files:
            if k.endswith("-off"):
                continue
            a, b = unpack(f[k]), unpack(f[k + "-off"])
            assert np.array_equal(a[~match], b[~match])
            summary = []
            for t in (a, b):
                miss = (~reg) & (y == 0)
                summary.append(
                    dict(
                        wrong_tool=int(sum(miss & (t == 2))),
                        wrong_direct=int(sum(miss & (t == 1))),
                        valid=int(sum((~reg) & (y == 1) & (t == 1))),
                        all4=sum(int(all(t[g] == y[g])) for g in groups.values()),
                        tool=int(sum(reg & (y == 2) & (t == 2))),
                        item=int(sum(reg & (y == t))),
                        exact=sum(int(all(t[g] == y[g])) for g in old_groups.values()),
                    )
                )
            records[k] = dict(
                original=summary[0],
                off=summary[1],
                drift=int(sum(a != np.concatenate([g[k] for g in ref.values()]))),
            )
    write(
        D / "cue.json",
        dict(
            code=sha(ROOT / "scripts/r71_cue.py"),
            plan=sha(ROOT / "docs/plans/r71-cue.md"),
            results=records,
        ),
    )
    print(records["train"], records["unique_q"], records[NEW], records[OLD])


if __name__ == "__main__":
    import sys

    if "--infer" in sys.argv:
        run()
    audit()
