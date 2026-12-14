"""Post hoc ID sensitivity on a frozen panel."""

import sys
import numpy as np
from r81_score import unpack, load, sha, STATES, QUESTIONS, D, OLD, NEW, write, read
from r73_train import ROOT

TAGS = dict(original="", han="松风青石", latin="PXMT", code="PX73", number="7365")
KEYS = [name[:-2] + seed for name in (OLD, NEW) for seed in ("42", "17", "73")]


def subset():
    return [
        r for r in load()["primary"] if r["style"] in QUESTIONS and r["kind"] in STATES
    ]


def run():
    from r79_infer import (
        verify,
        models,
        torch,
        Reader,
        sync,
        state,
        infer,
        design,
        measures,
    )
    from time import perf_counter

    verify()
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    heads = models()
    reader = Reader("B", "mps")
    out = {}
    rs = subset()
    t = perf_counter()
    for name, prefix in TAGS.items():
        rows = [
            dict(r, q=(f"会话标记【{prefix}】 " if prefix else "") + r["q"]) for r in rs
        ]
        qs = sorted(set(r["q"] for r in rows), key=lambda s: (len(s), s))
        assert len(qs) == 192
        bank = {}
        for j in range(0, len(qs), 16):
            b = qs[j : j + 16]
            bank.update(zip(b, reader.encode([state([s]) for s in b])[0], strict=True))
        q = np.stack([bank[r["q"]] for r in rows])
        for k in KEYS:
            mode, m = heads[k]
            x = measures(rows, mode)
            out[name + "/" + k] = infer(m, design("QL", q, x))
            if name == "latin" and k == NEW:
                ref = x[:, 20].copy()
            if name == "code" and mode == "inter-bind":
                x[:, 20] = ref
                out["clamp/" + k] = infer(m, design("QL", q, x))
        sync()
    path = D / "id-p.npz"
    np.savez_compressed(path, **out)
    write(
        D / "id-run.json",
        dict(
            hash=sha(path),
            plan=sha(ROOT / "docs/plans/r81-id.md"),
            device=reader.device,
            dtype=reader.dtype,
            load=reader.load,
            elapsed=perf_counter() - t,
            max_tokens=max(t // n for n, _, t in reader.sizes),
        ),
    )


def audit():
    rs = subset()
    info = read(D / "id-run.json")
    assert info["hash"] == sha(D / "id-p.npz") and info["plan"] == sha(
        ROOT / "docs/plans/r81-id.md"
    )
    ix = [
        i
        for i, r in enumerate(load()["primary"])
        if r["style"] in QUESTIONS and r["kind"] in STATES
    ]
    with np.load(D / "id-p.npz") as f, np.load(D / "primary-p.npz") as g:
        out = {}
        for name, p in f.items():
            tag, k = name.split("/")
            assert p.shape == (768, 4) and np.allclose(p.sum(1), 1)
            t = unpack(p).reshape(48, 4, 4)
            original = unpack(g[k][ix]).reshape(t.shape)
            latin = unpack(f["latin/" + k]).reshape(t.shape)
            if tag == "original":
                assert np.array_equal(t, original)
            out[name] = dict(
                false_tool=int((t[:, :2] == 2).sum()),
                live=int((t[:, 2:] == 2).sum()),
                A=int((t[:, :, 1] == [0, 0, 2, 2]).all(1).sum()),
                B=int((t[:, 1, :] == [1, 0, 0, 0]).all(1).sum()),
                diff=int((t != original).sum()),
                vs_latin=int((t != latin).sum()),
                static_gained_tool=int(((t[:, :2] == 2) & (latin[:, :2] != 2)).sum()),
                static_lost_tool=int(((t[:, :2] != 2) & (latin[:, :2] == 2)).sum()),
                by_source={
                    s: int((t[m : m + 24, :2] == 2).sum())
                    for s, m in [("Pine", 0), ("Reef", 24)]
                },
            )
        assert len(out) == 33
        assert [r["source"] for r in rs] == ["Pine"] * 384 + ["Reef"] * 384
        assert [(r["style"], r["kind"]) for r in rs] == [
            (q, h) for q in QUESTIONS for h in STATES
        ] * 48
    write(D / "id.json", out)


if __name__ == "__main__":
    if sys.argv[1:] == ["--infer"]:
        run()
    audit()
