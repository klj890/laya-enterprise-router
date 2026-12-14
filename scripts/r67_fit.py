"""R67 fixed-size augmentation design. Only preassigned fit components are used."""

from collections import Counter
from itertools import product
from time import perf_counter
import random
import numpy as np
import torch
from r57_fit import W, ROOT, M, read, write, sha, train, SEEDS
from r53_features import design
from r65_signals import measures, norm

D = ROOT / "reports/evidence/r72"
K = ROOT / "checkpoints/r72"
OLD = ROOT / "checkpoints/r62"


def derive(rs, bits):
    own = {
        (r["family"], r["q"]): r["h"]
        for r in rs
        if r["kind"] == "system" and r["width"] == 1
    }
    out = list(enumerate(rs))
    delete, mention, noise = map(int, bits)
    for i, r in enumerate(rs):

        def add(name, h, enabled, wrong=False):
            label = "retrieve" if enabled and wrong else r["execution"]
            out.append(
                (
                    i,
                    dict(
                        r,
                        rid=r["id"] + "/" + name,
                        h=h if enabled else r["h"],
                        execution=label,
                    ),
                )
            )

        if r["kind"] == "system" and r["factor"] == "valid":
            h = r["h"].splitlines()
            h.remove(own[r["family"], r["q"]])
            add("D", "\n".join(h), delete, True)
            add("N", r["h"] + "\n资料柜第三层放的是空白签到簿。", noise)
        if r["kind"] == "quad" and r["row"] == r["col"]:
            topic = norm(r["q"])
            note = (
                "检索目录：" + topic + "，待补资料。"
                if r["row"]
                else "问答页只列了“" + topic + "”，暂缺正文。"
            )
            add("M0", note, mention, True)
            add("M1", note + "\n" + r["h"], mention)
            revoke = (
                "下述登记已撤销，原文有误，不能据此执行。"
                if r["row"]
                else "以下为作废的误录条款。"
            )
            add("R", revoke + r["h"], True, True)
    return out


def indices(rs, order, n):
    groups = {}
    for r in rs:
        groups.setdefault((r["domain"], r["kind"] == "quad"), {})[r["component"]] = r[
            "group_index"
        ]
    selected = []
    rng = random.Random(order)
    for _, g in sorted(groups.items()):
        choices = sorted(g, key=g.get)
        if order:
            rng.shuffle(choices)
        selected.extend(choices[:n])
    assert len(set(selected)) == 8 * n
    return sorted(selected)


def main():
    torch.set_num_threads(2)
    for p, v in read(D / "design.json").items():
        assert sha(ROOT / p) == v
    meta = read(M / "B-train.json")
    assert meta["data"] == sha(W / "train.json") and meta["files"][
        "B-train.npz"
    ] == sha(W / "B-train.npz")
    data = read(W / "train.json")["train"]
    ids = [i for i, r in enumerate(data) if r["part"] == "fit"]
    rs = [data[i] for i in ids]
    assert len(rs) == 3840
    with np.load(W / "B-train.npz") as f:
        q = f["x"][ids, :768]
    output = {}
    for flags in product("01", repeat=3):
        bits = "".join(flags)
        derived = derive(rs, bits)
        rows = [r for i, r in derived]
        x = q[[i for i, r in derived]]
        assert len(rows) == 5120
        for mode in ["new", "raw", "null", "rich"] if bits == "111" else ["new"]:
            z = design("QL", x, measures(rows, mode))
            schemes = [(0, 8)]
            if bits == "111" and mode == "new":
                schemes.extend(product((0, 6801, 6802), (2, 4)))
            for order, n in schemes:
                gs = indices(rs, order, n)
                ix = [i for i, r in enumerate(rows) if r["component"] in gs]
                assert len(ix) == n * 640
                sub = [rows[i] for i in ix]
                for seed in SEEDS:
                    key = f"{mode}-{bits}-{order}-{n}-{seed}"
                    start = perf_counter()
                    params, losses = train(z[ix], sub, seed, "chain")
                    elapsed = perf_counter() - start
                    path = K / (key + ".npz")
                    np.savez(path, **params)
                    output[key] = dict(
                        groups=gs,
                        width=z.shape[1],
                        rows=len(sub),
                        labels=Counter(r["execution"] for r in sub),
                        seconds=elapsed,
                        losses=losses,
                        sha=sha(path),
                    )
                print(key, len(output), flush=True)
    old = read(ROOT / "reports/evidence/r62/fit.json")["models"]
    for seed in SEEDS:
        k = f"plus-8-{seed}"
        assert sha(OLD / (k + ".npz")) == old[k]["sha"]
    write(D / "fit.json", dict(models=output, design=sha(D / "design.json")))


if __name__ == "__main__":
    main()
