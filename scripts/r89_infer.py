"""Inference only, using frozen mmBERT question vectors."""

from time import perf_counter
import numpy as np
import torch
from r84_role import D, K, ROOT, read, write, NEW, OLD
from r84_role import load, sha
from r87_features import measures, clean
from r53_features import design
from r88_fit import model
from r59_predict import infer
from r48_reader import Reader, state, sync


def verify():
    for path in (D / "design.json", D / "lock.json"):
        for name, v in read(path).items():
            assert sha(ROOT / name) == v, name
    assert read(D / "fit.json")["design"] == sha(D / "design.json")


def models():
    out = {}

    def add(p, info, arch):
        assert sha(p) == info["sha"]
        with np.load(p, allow_pickle=False) as f:
            x = dict(f)
        u = x.pop("u")
        sd = x.pop("s")
        net = model(len(u), arch)
        net.load_state_dict({k: torch.tensor(v) for k, v in x.items()})
        return ("chain", u, sd, net.eval())

    for k, info in read(D / "fit.json")["models"].items():
        out[k] = ("scope", add(K / (k + ".npz"), info, k.split("-")[1]))
        if k[:-2] == NEW[:-2]:
            for mode in ("raw", "erase"):
                out[mode + "-" + k[-2:]] = (mode, out[k][1])
    for seed in (42, 17, 73):
        key = OLD[:-2] + str(seed)
        out[key] = (
            "legacy",
            add(
                ROOT / "checkpoints/r82" / (key + ".npz"),
                read(D.parent / "r82/fit.json")["models"][key],
                "shared",
            ),
        )
    return out


def main():
    torch.set_num_threads(2)
    verify()
    data = load()
    heads = models()
    assert torch.backends.mps.is_available()
    reader = Reader("B", "mps")
    queries = sorted(
        {
            clean(r["q"], mode)
            for rows in data.values()
            for r in rows
            for mode in ("legacy", "scope", "erase")
        },
        key=lambda q: (len(q), q),
    )
    bank = {}
    t = perf_counter()
    one = reader.encode([state([queries[0]])])[0][0]
    sync()
    first = perf_counter() - t
    start = perf_counter()
    for j in range(0, len(queries), 16):
        block = queries[j : j + 16]
        q = reader.encode([state([s]) for s in block])[0]
        bank.update(zip(block, q, strict=True))
    sync()
    record = dict(
        device=reader.device,
        dtype=reader.dtype,
        torch=str(torch.__version__),
        load=reader.load,
        first=first,
        unique=len(queries),
        encode=perf_counter() - start,
        cos=float(one @ bank[queries[0]]),
        max_tokens=max(t // n for n, _, t in reader.sizes),
        lock=sha(D / "lock.json"),
    )
    print(record, flush=True)
    record["scores"] = {}
    for part, rows in data.items():
        output = {}

        for mode in sorted({v[0] for v in heads.values()}):
            q = np.stack([bank[clean(r["q"], mode)] for r in rows])
            z = design("QL", q, measures(rows, mode))
            for k, (tag, head) in heads.items():
                if tag == mode:
                    p = infer(head, z)
                    assert np.isfinite(p).all() and np.max(abs(p.sum(1) - 1)) < 1e-5
                    output[k] = p
        path = D / (part + "-p.npz")
        np.savez_compressed(path, **output)
        record["scores"][part] = sha(path)
        print(part, len(output), len(rows), flush=True)
    write(D / "infer.json", record)


if __name__ == "__main__":
    main()
