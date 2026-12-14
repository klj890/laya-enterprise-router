"""Check actual projections, encode frozen input texts without truncation."""

from time import perf_counter
import sys
import platform
import numpy as np
import torch
from r41_cases import (
    DIR,
    EV,
    CACHE,
    sha,
    require,
    digest,
    read,
    save,
    requests,
    flatten,
    display,
    bound,
)
from r32_vectors import model
from r34_benchmark import split_input, states, serialize_state, encode
from evidence_study import choose


def constant():
    return set(
        read(EV / "context-dispatch-2026-12-12/results.json")["ignored_constant_lines"]
    )


def text(r, key):
    if key == "N":
        return ""
    if key == "O":
        return "\n".join(f for i, f in enumerate(r["frags"]) if i in r["sets"][0])
    if key == "L":
        return choose(r["q"], r["h"])
    require(key == "F", "arm")
    return r["h"]


def training_rows(rows):
    # Mix real shared context and isolated question/context projections, never model-selected train labels.
    return [
        r
        for r in rows
        if r["kind"] in ("quad", "pressure")
        or (r["kind"] == "system" and r["width"] in (1, 8))
        or r["kind"] == "recover"
    ]


def wanted(rows, train=False, selected=None):
    singles = set()
    pairs = set()
    for i, r in enumerate(rows):
        singles.add((r["q"],))
        singles.update((h,) for h in r["frags"])
        hs = (
            ([r["h"]] if train else [text(r, k) for k in "FLON"])
            if selected is None
            else [v[i] for v in selected.values()]
        )
        for h in hs:
            if h:
                singles.add((h,))
                pairs.add((h, r["q"]))
    return sorted(singles | pairs)


def load_bank(s, keys, extra=False):
    tag = s + ("-S" if extra else "")
    m = read(DIR[s] / (tag + "-vectors.json"))
    path = CACHE / (tag + ".npy")
    require(m["keys"] == digest(keys) and sha(path) == m["sha"], "vector drift")
    return dict(zip(keys, np.load(path, allow_pickle=False), strict=True))


def bank(s):
    rows = flatten(requests(s))
    if s == "train":
        rows = training_rows(rows)
    return rows, load_bank(s, wanted(rows, s == "train"))


def project(agent, reqs):
    ignored = constant()
    mismatch = []
    projected = []
    for r in reqs:
        pairs, _, reason = split_input(display(r), agent.tok, ignored)
        if pairs != [(t["q"], "\n".join(r["frags"])) for t in r["tasks"]]:
            mismatch.append([r["id"], reason])
        else:
            projected.extend(
                dict(t, q=q, h=h) for t, (q, h) in zip(r["tasks"], pairs, strict=True)
            )
    return dict(
        mismatch=mismatch, projected=bound(projected, lambda t: (t["q"], t["h"]))
    )


def vectorize(agent, keys, s, extra=False, **meta):
    tag = s + ("-S" if extra else "")
    file = DIR[s] / (tag + "-vectors.json")
    require(not file.exists(), "encoded")
    start = perf_counter()
    seq = [states(*k) for k in keys]
    sizes = list(
        map(len, agent.tok([serialize_state(v["state"]) for v in seq])["input_ids"])
    )
    require(max(sizes, default=0) <= 256, ("would truncate", max(sizes, default=0)))
    vectors = np.empty((len(seq), 768), dtype=np.float32)
    order = sorted(range(len(keys)), key=sizes.__getitem__)
    logs = []
    for j in range(0, len(keys), 16):
        batch = order[j : j + 16]
        vectors[batch] = encode(agent, [seq[i] for i in batch], logs)
    torch.mps.synchronize()
    elapsed = perf_counter() - start
    path = CACHE / (tag + ".npy")
    np.save(path, vectors)
    save(
        file,
        dict(
            keys=digest(keys),
            n=len(keys),
            sha=sha(path),
            max_tokens=max(sizes, default=0),
            above128=sum(t > 128 for t in sizes),
            seconds=elapsed,
            batches=logs,
            device="MPS FP32",
            torch=str(torch.__version__),
            platform=platform.platform(),
            code=sha(__file__),
            **meta,
        ),
    )
    print(tag, len(keys), round(elapsed, 2), flush=True)


def main(s):
    if s in ("A", "B"):
        from r46_lock import verify

        verify()
    reqs = requests(s)
    require(digest(reqs) == read(DIR[s] / (s + "-qc.json"))["digest"], "request drift")
    start = perf_counter()
    agent = model()
    agent.model.encoder.eval()
    duration = perf_counter() - start
    projection = project(agent, reqs)
    print(
        s, "projected", len(projection["mismatch"]), projection["projected"], flush=True
    )
    if s == "pilot":
        save(DIR[s] / "pilot-projection.json", projection)
        return
    rows = flatten(reqs)
    if s == "train":
        rows = training_rows(rows)
    vectorize(
        agent, wanted(rows, s == "train"), s, load_s=duration, projection=projection
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for s in sys.argv[1:]:
        main(s)
