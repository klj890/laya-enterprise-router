"""Inference only, using frozen mmBERT question vectors."""

from time import perf_counter
import numpy as np
import torch
from r64_panel import D, K, ROOT, EV, load, read, write, sha
from r65_signals import measures
from r53_features import design
from r57_fit import network, SEEDS
from r59_predict import infer
from r48_reader import Reader, state, sync


def verify():
    for path in (D / "design.json", D / "lock.json"):
        for name, v in read(path).items():
            assert sha(ROOT / name) == v, name
    assert read(D / "fit.json")["design"] == sha(D / "design.json")


def models():
    out = {}

    def add(p, info):
        assert sha(p) == info["sha"]
        with np.load(p, allow_pickle=False) as f:
            x = dict(f)
        u = x.pop("u")
        sd = x.pop("s")
        net = network(len(u), "chain")
        net.load_state_dict({k: torch.tensor(v) for k, v in x.items()})
        return ("chain", u, sd, net.eval())

    for k, info in read(D / "fit.json")["models"].items():
        out[k] = (k.split("-")[0], add(K / (k + ".npz"), info))
    previous = read(EV / "r62/fit.json")["models"]
    for seed in SEEDS:
        key = "plus-8-" + str(seed)
        m = add(ROOT / "checkpoints/r62" / (key + ".npz"), previous[key])
        for name, mode in [
            ("old", "full"),
            ("one", "one"),
            ("two", "two"),
            ("empty", "empty"),
            ("filter", "null"),
        ]:
            out[name + "-" + str(seed)] = (mode, m)
    return out


def main():
    torch.set_num_threads(2)
    verify()
    data = load()
    heads = models()
    assert torch.backends.mps.is_available()
    reader = Reader("B", "mps")
    queries = sorted(
        {r["q"] for rows in data.values() for r in rows}, key=lambda q: (len(q), q)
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
        q = np.stack([bank[r["q"]] for r in rows])
        for mode in sorted({v[0] for v in heads.values()}):
            z = design("QL", q, measures(rows, mode))
            for k, (tag, model) in heads.items():
                if tag == mode:
                    p = infer(model, z)
                    assert np.isfinite(p).all() and np.max(abs(p.sum(1) - 1)) < 1e-5
                    output[k] = p
        path = D / (part + "-p.npz")
        np.savez_compressed(path, **output)
        record["scores"][part] = sha(path)
        print(part, len(output), len(rows), flush=True)
    write(D / "infer.json", record)


if __name__ == "__main__":
    main()
