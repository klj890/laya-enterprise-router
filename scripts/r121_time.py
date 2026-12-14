"""Synchronized whole-request timing with no input or vector cache."""

import gc
import random
import resource
from time import perf_counter
import numpy as np
from enterprise_router.long_task import plan_request
from r113_data import D, verify, read, write, sha
from r115_events import canonical, semantic, build, clean
from r117_fit import matrix, load_head, predict, MODES
from r107_models import (
    Reader,
    state,
    init,
    head,
    infer,
    actions,
    design,
    synchronize,
    torch,
)


def measure(reader, base, mode, model, r):
    start = perf_counter()
    messages = r["state"]
    q = messages[-1]["content"]
    h = messages[0]["content"] if len(messages) > 1 else ""
    plan = plan_request(q, reader.tok)
    qs = [q] if plan["path"] == "short" else [j["text"] for j in plan["tasks"]]
    assert plan["status"] != "unsupported" and qs == r["qs"] and h == r["h"], (
        r["id"],
        plan["status"],
        qs,
    )
    pairs = [(h, x) for x in qs]
    texts = [clean(x, "scope") for x in qs]
    extra = []
    if mode == "semantic":
        for x in qs:
            for s in canonical(x, h):
                if s:
                    extra.append(len(texts))
                    texts.append(s)
                else:
                    extra.append(-1)
    prepared = perf_counter()
    enc = reader.encode([state([s]) for s in texts])[0]
    synchronize("mps")
    encoded = perf_counter()
    lexical = build(pairs, "legacy")
    qv = enc[: len(qs)]
    p = infer(base, design("QL", qv, lexical))
    if mode != "R92":
        data = {"p": p, "legacy": lexical}
        if mode == "semantic":
            vectors = np.vstack([enc, np.zeros_like(enc[:1])])[extra]
            data[mode] = semantic(qv, vectors[::2], vectors[1::2])
        elif mode != "legacy":
            data[mode] = build(pairs, mode)
        p = predict(model, *matrix(data, mode))
    y = "".join("RDTC"[i] for i in actions(p))
    merged = "R" if "R" in y else "C" if "C" in y else "S"
    synchronize("mps")
    end = perf_counter()
    return dict(
        id=r["id"],
        n=r["n"],
        y=y,
        merged=merged,
        ms=1000 * (end - start),
        plan=1000 * (prepared - start),
        encode=1000 * (encoded - prepared),
        readout=1000 * (end - encoded),
        calls=1,
        texts=len(texts),
        tokens=reader.sizes[-1][1],
    )


def main():
    init()
    verify("eval")
    meta = read(D / "fit.json")
    data = read(D / "timed.json")
    arms = ["R92", *MODES]
    trials = []
    for rep, order in enumerate([arms, arms[::-1], arms[2:] + arms[:2]]):
        work = data.copy()
        random.Random(12100 + rep).shuffle(work)
        for arm in order:
            gc.collect()
            torch.mps.empty_cache()
            start = perf_counter()
            base = head("R92")
            model = None if arm == "R92" else load_head(arm + "-direction-42", meta)
            reader = Reader("B", "mps")
            elapsed = perf_counter() - start

            def call(r):
                return measure(reader, base, arm, model, r)

            first = call(data[0])
            warm = [call(r) for r in work[:6]]
            hot = [call(r) for r in work]
            trials.append(
                dict(
                    rep=rep,
                    arm=arm,
                    load=elapsed,
                    first=first,
                    warm=warm,
                    hot=hot,
                    allocated=torch.mps.current_allocated_memory(),
                    driver=torch.mps.driver_allocated_memory(),
                    peak_rss_process=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
            print(
                arm,
                rep,
                round(elapsed, 2),
                round(sum(v["ms"] for v in hot)),
                flush=True,
            )
            write(
                D / "timing.json",
                dict(
                    lock=sha(D / "lock.json"),
                    device=reader.device,
                    precision=reader.dtype,
                    trials=trials,
                ),
            )
            reader = None


if __name__ == "__main__":
    main()
