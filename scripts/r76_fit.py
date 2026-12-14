"""R75–78 factorial controls. No access to confirmation documents."""

from itertools import product
from collections import Counter
from time import perf_counter
import numpy as np
import torch
from r73_train import D, K, ROOT, W, read, write, expand
from r67_fit import derive, train, sha, SEEDS, design, M
from r77_binding import measures
from r48_reader import Reader, state, sync


def main():
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    for p, v in read(D / "design.json").items():
        assert sha(ROOT / p) == v
    meta = read(M / "B-train.json")
    assert meta["data"] == sha(W / "train.json") and meta["files"][
        "B-train.npz"
    ] == sha(W / "B-train.npz")
    data = read(W / "train.json")["train"]
    ids = [i for i, r in enumerate(data) if r["part"] == "fit"]
    base = derive([data[i] for i in ids], "111")
    with np.load(W / "B-train.npz") as f:
        original = f["x"][ids, :768][[i for i, r in base]]
    fam = read(D / "train.json")
    queries = sorted({r["q"] for r in expand(fam, "cross")}, key=lambda q: (len(q), q))
    reader = Reader("B", "mps")
    bank = {}
    start = perf_counter()
    for j in range(0, len(queries), 16):
        block = queries[j : j + 16]
        x = reader.encode([state([s]) for s in block])[0]
        bank.update(zip(block, x, strict=True))
    sync()
    enc = dict(
        n=len(queries),
        seconds=perf_counter() - start,
        load=reader.load,
        device=reader.device,
        dtype=reader.dtype,
        max_tokens=max(t // n for n, _, t in reader.sizes),
    )
    output = {}
    for arm in ["base", "repeat", "cross"]:
        extra = expand(fam, arm) if arm != "base" else []
        rs = [r for _, r in base] + extra
        q = np.vstack([original, *[bank[r["q"]] for r in extra]])
        assert len(rs) == len(q) == 5120 + len(extra)
        for cue, b in product(("keep", "mask", "inter"), ("plain", "bind")):
            tag = cue + "-" + b
            z = design("QL", q, measures(rs, tag))
            for seed in SEEDS:
                key = f"{arm}-{tag}-{seed}"
                t = perf_counter()
                params, losses = train(z, rs, seed, "chain")
                elapsed = perf_counter() - t
                path = K / (key + ".npz")
                np.savez(path, **params)
                prev = None
                if arm == "base" and tag == "keep-plain":
                    old = ROOT / "checkpoints/r72" / f"new-111-0-8-{seed}.npz"
                    assert (
                        sha(old)
                        == read(D.parent / "r72/fit.json")["models"][old.stem]["sha"]
                    )
                    with np.load(old) as f:
                        prev = max(
                            float(np.max(abs(f[k] - v))) for k, v in params.items()
                        )
                    assert prev < 1e-5, prev
                output[key] = dict(
                    width=z.shape[1],
                    rows=len(rs),
                    labels=Counter(r["execution"] for r in rs),
                    seconds=elapsed,
                    losses=losses,
                    sha=sha(path),
                    baseline_max_abs=prev,
                )
            print(arm, tag, len(output), flush=True)
    write(
        D / "fit.json", dict(models=output, encoding=enc, design=sha(D / "design.json"))
    )


if __name__ == "__main__":
    main()
