"""One-time recovery of filenames shadowed by case folding on APFS."""

import torch
import numpy as np
from r41_cases import read, save, require, sha, CACHE
from r43_heads import R, fit, store, partition, predict, stem, make_x
from r42_vectors import bank


def recover():
    torch.set_num_threads(2)
    original = read(R / "fit.json")
    require(sha(R / "original-heads.txt") == original["code"], "archive code")
    rows, v = bank("train")
    x = make_x(rows, v, [r["h"] for r in rows])
    f = partition(rows)
    replay = {}
    for k, rec in original["fits"].items():
        if stem(k) == k:
            continue
        require(not (CACHE / (stem(k) + ".npz")).exists(), "already recovered")
        log = []
        oof = np.full((len(rows), 4), np.nan)
        for j in range(4):
            tr = [i for i, t in enumerate(f) if t != j]
            out = [i for i, t in enumerate(f) if t == j]
            h, r = fit(x, rows, tr, rec["arm"], rec["seed"])
            oof[out] = predict(h, x[out])
            log.append(r["seconds"])
        h, r = fit(x, rows, list(range(len(f))), rec["arm"], rec["seed"])
        path = R / (stem(k) + "-oof.npy")
        np.save(path, oof)
        replay[k] = dict(
            seconds=log + [r["seconds"]], sha=store(h, k), oof_sha=sha(path)
        )
        require(all(replay[k][key] == rec[key] for key in ("sha", "oof_sha")), k)
        print(k, "byte identical", flush=True)
    save(
        R / "recovery.json",
        dict(
            trigger="case-insensitive volume shadowed plain arms at readback before full dev scoring",
            code=sha(__file__),
            heads=sha("scripts/r43_heads.py"),
            replay=replay,
        ),
    )


if __name__ == "__main__":
    recover()
