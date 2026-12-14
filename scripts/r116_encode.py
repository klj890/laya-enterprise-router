"""Encode only specified worksets. No family or category features."""

import sys
import time
import numpy as np
from r113_data import D, K, get, write, read, sha, verify
from r115_events import canonical, semantic, build, evidence, clean
from r107_models import (
    init,
    Reader,
    state,
    synchronize,
    head,
    infer,
    design,
    actions,
    torch,
)


def baseline(name, q, lex):
    p = infer(head(name), design("QL", q, lex))
    assert np.isfinite(p).all() and np.max(abs(p.sum(1) - 1)) < 1e-5
    return p


def run(stage):
    init()
    verify(stage)
    rows = (
        get(D / "train.gz")
        if stage == "train"
        else get(D / "panel.gz") + get(D / "old.gz")
    )
    pairs = [(r["h"], r["q"]) for r in rows]
    t = time.perf_counter()
    reader = Reader("B", "mps")
    texts = [(clean(q, "scope"), *canonical(q, h)) for h, q in pairs]
    unique = sorted(
        {s for triple in texts for s in triple if s}, key=lambda s: (len(s), s)
    )
    bank = {"": np.zeros(768, dtype=np.float32)}
    start = time.perf_counter()
    for i in range(0, len(unique), 16):
        block = unique[i : i + 16]
        vec = reader.encode([state([s]) for s in block])[0]
        bank.update(zip(block, vec, strict=True))
        if i % 1024 == 0:
            print(i, len(unique), flush=True)
    synchronize("mps")
    elapsed = time.perf_counter() - start
    q, a, b = [np.stack([bank[u[j]] for u in texts]) for j in range(3)]
    data = {"semantic": semantic(q, a, b)}
    for mode in ["legacy", "tail", "event"]:
        data[mode] = build(pairs, mode)
    data["p"] = baseline("R92", q, data["legacy"])
    path = K / (stage + ".npz")
    np.savez_compressed(path, **data)
    meta = dict(
        stage=stage,
        scope=sha(D / ("design.json" if stage == "train" else "lock.json")),
        load=reader.load,
        encode_seconds=elapsed,
        device=reader.device,
        precision=reader.dtype,
        torch=str(torch.__version__),
        rows=len(rows),
        unique=len(unique),
        max_tokens=max(t // n for n, _, t in reader.sizes),
        total_seconds=time.perf_counter() - t,
        sha=sha(path),
    )
    if stage == "eval":
        for k in ("R92", "R102"):
            p = data["p"] if k == "R92" else baseline(k, q, data["legacy"])
            prev = read(D.parent / "r112" / (k + ".json"))["pred"]
            y = "".join("RDTC"[i] for i in actions(p[-1488:-768]))
            gold = "".join(v for i, v in enumerate(prev) if i % 23 < 15)
            assert y == gold, (k, sum(i != j for i, j in zip(y, gold)))
            meta[k + "_verified"] = len(y)
        from r113_data import save

        save(D / "trace.gz", [evidence(q, h)[1] for h, q in pairs[:4176]])
    print(meta, flush=True)
    write(D / (stage + "-encode.json"), meta)


if __name__ == "__main__":
    assert sys.argv[1] in ("train", "eval")
    run(sys.argv[1])
