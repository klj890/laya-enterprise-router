"""Score the locked panels on a real frozen checkpoint without fitting."""

from time import perf_counter
import numpy as np
import torch
from r52_evaluate import W, ROOT, read, write, sha, SEEDS
from r54_panel import D, K, SOURCES, inputs, project
from r57_fit import network, pca, M
from r53_features import design, lexical
from r48_reader import Reader, keys, views, sync
from r49_heads import lp, ttt, TTTHead, E


def verify():
    lock = read(D / "lock.json")
    for p, h in {**lock["files"], **read(D / "design.json")}.items():
        assert sha(ROOT / p) == h, p
    assert sha(D / "design.json") == read(D / "fit.json")["design"]


def load_heads():
    heads = {}
    for k, m in read(D / "fit.json")["models"].items():
        path = K / (k + ".npz")
        assert sha(path) == m["sha"]
        with np.load(path, allow_pickle=False) as f:
            v = dict(f)
        if m["mode"] == "ttt":
            t = TTTHead(E)
            for name, x in v.items():
                setattr(t, name, x)
            t.ready = True
            heads[k] = (t, v)
        else:
            model = network(m["shape"][1], m["mode"])
            u = v.pop("u")
            sd = v.pop("s")
            model.load_state_dict({a: torch.tensor(b) for a, b in v.items()})
            heads[k] = (m["mode"], u, sd, model.eval())
    for seed in SEEDS:
        k = f"B-chain-8-{seed}"
        path = W / (k + ".npz")
        assert sha(path) == read(M / "B-fit.json")["models"][k]["sha"]
        with np.load(path, allow_pickle=False) as f:
            v = dict(f)
        model = network(2305, "chain")
        u = v.pop("mu")
        sd = v.pop("sd")
        model.load_state_dict({a: torch.tensor(b) for a, b in v.items()})
        heads[f"B-{seed}"] = ("chain", u, sd, model.eval())
    return heads


@torch.inference_mode()
def infer(head, x):
    mode, u, sd, model = head
    return lp(mode, model(torch.from_numpy((x - u) / sd))).exp().numpy()


def score(rows, x, raw, heads):
    signals = lexical(rows)
    out = {}
    for k, head in heads.items():
        name = k.split("-")[0]
        if name == "B":
            z = x
        elif name in ("J", "X"):
            z = raw if name == "J" else x
            if k.endswith("ttt"):
                out[k] = ttt(head[0], z)
                continue
            if "-pca-" in k:
                z = pca(z, heads[name + "-ttt"][1])
        else:
            z = design(name, x[:, :768], signals)
        out[k] = infer(head, z)
    return out


def encode(data, reader):
    texts = sorted(
        {s for rows in data.values() for r in rows for s in keys(r) if s},
        key=lambda s: (len(s), s),
    )
    bank = {}
    native = {}
    t = perf_counter()
    single, _ = reader.encode([texts[0]])
    sync()
    first = perf_counter() - t
    start = perf_counter()
    for j in range(0, len(texts), 16):
        block = texts[j : j + 16]
        x, raw = reader.encode(block)
        bank.update(zip(block, x, strict=True))
        native.update(zip(block, raw, strict=True))
        if j % 1600 == 0:
            print(j, len(texts), round(perf_counter() - start, 2), flush=True)
    sync()
    meta = dict(
        count=len(texts),
        device=reader.device,
        dtype=reader.dtype,
        torch=str(torch.__version__),
        load=reader.load,
        first=first,
        seconds=perf_counter() - start,
        cos=float(single[0] @ bank[texts[0]]),
        max_tokens=max(p // n for n, v, p in reader.sizes),
    )
    return bank, native, meta


def main():
    verify()
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    heads = load_heads()
    data = inputs()
    parts = {s: data[s] for s in (*SOURCES, "stress")}
    for s in SOURCES:
        for tag in ("pick", "oracle", "none"):
            parts[s + "-" + tag] = project(data[s], tag)
    reader = Reader("B", "mps")
    bank, native, meta = encode(parts, reader)
    print(meta, flush=True)
    hashes = {}
    for s, rows in data.items():
        if s in ("lang", "dev"):
            path = W / f"B-{s}.npz"
            assert sha(path) == read(M / "B-train.json")["files"][path.name]
            with np.load(path) as f:
                x, raw = f["x"], f["raw"]
        else:
            x = views(rows, bank)
            raw = np.stack([native[keys(r)[2]] for r in rows])
        out = score(rows, x, raw, heads)
        if s in SOURCES:
            for tag in ("pick", "oracle", "none"):
                a = views(parts[s + "-" + tag], bank)
                for seed in SEEDS:
                    out[f"{tag}-{seed}"] = infer(heads[f"B-{seed}"], a)
        if s in ("dev", "lang"):
            with np.load(M / f"B-{s}-p.npz") as old:
                for seed in SEEDS:
                    assert np.allclose(
                        out[f"B-{seed}"], old[f"B-chain-8-{seed}"], atol=1e-5
                    )
        assert all(
            v.shape == (len(rows), 4)
            and np.isfinite(v).all()
            and abs(v.sum(1) - 1).max() < 1e-5
            for v in out.values()
        )
        path = D / (s + "-p.npz")
        np.savez_compressed(path, **out)
        hashes[s] = sha(path)
        print(s, len(out), len(rows), flush=True)
    write(
        D / "inference.json", dict(meta=meta, hashes=hashes, lock=sha(D / "lock.json"))
    )


if __name__ == "__main__":
    main()
