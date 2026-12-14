"""Exploratory interventions after observing ID sensitivity."""

from itertools import product, permutations
import sys
import numpy as np
from r81_id import D, ROOT, KEYS, subset, unpack, read, write, sha

PAIRS = [("PXMT", "PX73"), ("KTUV", "KT48"), ("JSBN", "JS09"), ("MRFC", "MR16")]
BITS = ["".join(b) for b in product("01", repeat=3)]
MODELS = KEYS[3:]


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

    verify()
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    heads = models()
    reader = Reader("B", "mps")
    out = {}
    rs = subset()
    for a, b in PAIRS:
        bank = []
        for prefix in (a, b):
            rows = [dict(r, q=f"会话标记【{prefix}】 " + r["q"]) for r in rs]
            qs = sorted(set(r["q"] for r in rows), key=lambda s: (len(s), s))
            assert len(qs) == 192
            emb = {}
            for j in range(0, len(qs), 16):
                block = qs[j : j + 16]
                emb.update(
                    zip(
                        block,
                        reader.encode([state([s]) for s in block])[0],
                        strict=True,
                    )
                )
            bank.append(
                (np.stack([emb[r["q"]] for r in rows]), measures(rows, "inter-bind"))
            )
        for bits in BITS:
            u, v, w = map(int, bits)
            sig = bank[v][1].copy()
            sig[:, 20] = bank[w][1][:, 20]
            z = design("QL", bank[u][0], sig)
            for k in MODELS:
                out[f"{b}/{k}/{bits}"] = infer(heads[k][1], z)
        sync()
    path = D / "channel-p.npz"
    np.savez_compressed(path, **out)
    write(
        D / "channel-run.json",
        dict(
            hash=sha(path),
            plan=sha(ROOT / "docs/plans/r81-channels.md"),
            device=reader.device,
            dtype=reader.dtype,
            max_tokens=max(t // n for n, _, t in reader.sizes),
        ),
    )


def audit():
    meta = read(D / "channel-run.json")
    assert meta["hash"] == sha(D / "channel-p.npz") and meta["plan"] == sha(
        ROOT / "docs/plans/r81-channels.md"
    )
    result = {}
    with np.load(D / "channel-p.npz") as f, np.load(D / "id-p.npz") as g:
        assert len(f) == 96
        for a, b in PAIRS:
            for k in MODELS:
                v = {}
                for bits in BITS:
                    p = f[f"{b}/{k}/{bits}"]
                    assert p.shape == (768, 4) and np.allclose(p.sum(1), 1)
                    t = unpack(p)
                    if b == "PX73" and bits in ("000", "111", "110"):
                        tag = {"000": "latin", "111": "code", "110": "clamp"}[bits]
                        assert np.array_equal(t, unpack(g[tag + "/" + k]))
                    v[bits] = int((t.reshape(48, 4, 4)[:, :2] == 2).sum())
                phi = np.zeros(3)
                for order in permutations(range(3)):
                    key = list("000")
                    for i in order:
                        before = v["".join(key)]
                        key[i] = "1"
                        phi[i] += (v["".join(key)] - before) / 6
                assert abs(phi.sum() - (v["111"] - v["000"])) < 1e-6
                result[f"{a}/{b}/{k}"] = dict(counts=v, phi=phi.tolist())
    write(D / "channels.json", result)


if __name__ == "__main__":
    if sys.argv[1:] == ["--infer"]:
        run()
    audit()
