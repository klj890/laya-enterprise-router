"""Frozen run-3 embeddings. Never truncate a projected training input."""

from r31_coverage import OUT, EV, ROOT, read, lines, save, sha, digest, require, group
from time import perf_counter
import sys
import resource
import platform
import numpy as np

CACHE = ROOT / "checkpoints/r33-research"
CONTROL = EV / "r32-controls"
TRAIN = EV / "r32-training/requests.jsonl"
VALID = EV / "r32-validation/requests.jsonl"
OLD = EV / "consumer-decisions-2026-12-12"


def flatten(requests, split):
    result = []
    for r in requests:
        require(r["split"] == split, "split")
        for i, t in enumerate(r["tasks"]):
            result.append(
                dict(
                    id=r["id"] + "#" + str(i),
                    family=r["family"],
                    conversation=r["family"],
                    request=r["id"],
                    domain=r["domain"],
                    source="new" if split == "train" else split,
                    split=split,
                    stratum=r["stratum"],
                    q=t["q"],
                    h=r["history"],
                    action=t["action"],
                    execution=t["execution"],
                    aux=t.get("aux", [None] * 5),
                )
            )
    return result


def old_rows():
    d = read(OUT / "train.json")
    inv = read(OUT / "inventory.json")
    require(
        all(digest(rows) == inv["coverage"][k]["sha256"] for k, rows in d.items()),
        "inventory drift",
    )
    return [r for k, rows in d.items() if k not in ("data", "relation") for r in rows]


def cases(part):
    if part == "old":
        return old_rows()
    if part == "new":
        return flatten(lines(TRAIN), "train")
    if part == "dev":
        return [
            r
            for k, rows in read(OUT / "development.json").items()
            if k != "direct"
            for r in rows
        ]
    raise ValueError(part)


def cachefile(part):
    return CACHE / (part + ".npy")


def load(part):
    rows = cases(part)
    meta = read(CONTROL / (part + ".json"))
    require(
        meta["rows_sha"] == digest(rows)
        and meta["vectors_sha"] == sha(cachefile(part)),
        "cache drift",
    )
    return rows, np.load(cachefile(part), allow_pickle=False)


def model():
    import torch
    from enterprise_router.runtime import load_agent

    for line in (OLD / "laya.sha256").read_text().splitlines():
        d, name = line.split()
        require(sha(ROOT / name) == d, name)
    torch.set_num_threads(2)
    require(torch.backends.mps.is_available(), "MPS unavailable")
    agent = load_agent(ROOT / "checkpoints/run-3", "mps")
    p = next(agent.model.encoder.parameters())
    require(
        p.device.type == "mps" and p.dtype == torch.float32, "device or dtype drift"
    )
    return agent


def encode(agent, rows):
    import torch
    from run_context_applicability import states, embed

    xs = {}
    codes = []
    for r in rows:
        q, h = r["q"], r["h"]
        codes.append(
            [xs.setdefault(key, len(xs)) for key in ((q,), (h, q) if h else (q,))]
        )
    seq = [states(*item) for item in xs]
    from laya.common import serialize_state

    lengths = [
        len(ids)
        for ids in agent.tok([serialize_state(x["state"]) for x in seq])["input_ids"]
    ]
    require(max(lengths) <= 256, "would truncate")
    order = sorted(range(len(xs)), key=lengths.__getitem__)
    result = []
    timing = []
    t = perf_counter()
    for i in range(0, len(seq), 256):
        batch = [seq[j] for j in order[i : i + 256]]
        result.append(embed(agent, batch))
        torch.mps.synchronize()
        timing.append(
            [len(batch), perf_counter() - t, torch.mps.driver_allocated_memory()]
        )
    v = np.concatenate(result)[np.argsort(order)][np.array(codes)]
    return v, dict(
        unique=len(xs),
        max_tokens=max(lengths),
        over128=sum(n > 128 for n in lengths),
        sampled_driver_bytes=max(z[2] for z in timing),
        batches=timing,
    )


def main(part):
    import torch
    from run_context_applicability import states, embed

    rows = cases(part)
    if part in ("old", "new"):
        require(all(r["split"] == "train" for r in rows), "no training leakage")
    start = perf_counter()
    agent = model()
    loaded = perf_counter()
    embed(agent, [states(rows[0]["q"])])
    torch.mps.synchronize()
    cold = perf_counter()
    x, meta = encode(agent, rows)
    seconds = perf_counter() - cold
    CACHE.mkdir(exist_ok=True)
    np.save(cachefile(part), x)
    info = dict(
        **meta,
        device="mps",
        platform=platform.platform(),
        torch=str(torch.__version__),
        precision=str(x.dtype),
        part=part,
        shape=list(x.shape),
        requests=len(group(rows, lambda r: r["request"])),
        rows_sha=digest(rows),
        vectors_sha=sha(cachefile(part)),
        code=sha(__file__),
        load_s=loaded - start,
        first_s=cold - loaded,
        encoding_s=seconds,
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save(CONTROL / (part + ".json"), info)
    print(part, x.shape, meta["sampled_driver_bytes"], seconds)


if __name__ == "__main__":
    main(sys.argv[1])
