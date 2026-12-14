"""Frozen public diagnostic regression. No text or labels included in new artifacts."""

import torch
from r41_cases import EV, read, save, group, require, sha, lines, SEEDS, route, digest
from r32_public import FILE
from r32_vectors import model, flatten
from r34_benchmark import states, encode, serialize_state
from r43_heads import predict, restore, act, make_x


def main():
    dest = EV / "r44/public.json"
    spec = read(EV / "r32-controls/public.json")
    require(not dest.exists() and sha(FILE) == spec["sha"], "source drift or exists")
    rows = flatten(lines(FILE), "external")
    keys = sorted(
        {k for r in rows for k in [(r["q"],), (r["h"],), (r["h"], r["q"])] if k[0]}
    )
    agent = model()
    agent.model.encoder.eval()
    logs = []
    vs = {}
    sizes = list(
        map(
            len,
            agent.tok([serialize_state(states(*k)["state"]) for k in keys])[
                "input_ids"
            ],
        )
    )
    require(max(sizes) <= 256, "oversize")
    seq = sorted(range(len(keys)), key=sizes.__getitem__)
    for i in range(0, len(keys), 16):
        batch = [keys[j] for j in seq[i : i + 16]]
        vs.update(
            zip(batch, encode(agent, [states(*k) for k in batch], logs), strict=True)
        )
    raw = {}
    stats = {}
    for domain, g in group(rows, lambda r: r["domain"]).items():
        x = make_x(g, vs, [r["h"] for r in g])
        pairs = spec["stats"][domain]["pairs"]
        for seed in SEEDS:
            for arm in ("A", "M"):
                key = domain + "-" + arm + str(seed)
                p = predict(restore(arm + str(seed)), x)
                hit = {
                    r["request"]: route(act(t)) == r["action"]
                    for r, t in zip(g, p, strict=True)
                }
                raw[key] = p.tolist()
                stats[key] = dict(
                    strict=[sum(hit[u] and hit[v] for u, v in pairs), len(pairs)],
                    sides={
                        a: [sum(hit[r["request"]] for r in v), len(v)]
                        for a, v in group(g, lambda r: r["action"]).items()
                    },
                )
                print(key, stats[key], flush=True)
    save(
        dest,
        dict(
            code=sha(__file__), rows=digest(rows), sha=sha(FILE), stats=stats, raw=raw
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
