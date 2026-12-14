"""Serial whole request benchmark, no cross-request feature cache."""

import random
import resource
from time import perf_counter
import torch
import numpy as np
from enterprise_router.long_task import plan_request
from r99_infer import (
    verify,
    models,
    Reader,
    state,
    sync,
    read,
    write,
    D,
    sha,
    design,
    infer,
)
from r49_heads import actions
from r87_features import features as signals, clean
from r93_fitdata import OLD, NEW


def main():
    torch.set_num_threads(2)
    verify()
    assert torch.backends.mps.is_available()
    heads = {k: v for k, v in models().items() if k in (OLD, NEW)}
    reader = Reader("B", "mps")

    def measure(r, k):
        reader.sizes.clear()
        mode, m = heads[k]
        msg = r["state"]
        t = perf_counter()
        last = msg[-1]["content"]
        plan = plan_request(last, reader.tok)
        qs = [last] if plan["path"] == "short" else [v["text"] for v in plan["tasks"]]
        h = msg[0]["content"] if len(msg) > 1 else ""
        result = []
        calls = 0
        if qs and plan["status"] != "unsupported":
            q = reader.encode([state([clean(s, mode)]) for s in qs])[0]
            calls += 1
            z = design("QL", q, np.array([signals(s, h, mode) for s in qs], np.float32))
            result = actions(infer(m, z)).tolist()
        merged = (
            "retrieve"
            if 0 in result
            else "clarify"
            if 3 in result
            else "skip"
            if result
            else "unsupported"
        )
        sync()
        ms = 1000 * (perf_counter() - t)
        return dict(
            id=r["id"],
            n=r["n"],
            actions=result,
            merged=merged,
            ms=ms,
            calls=calls,
            aligned=h == r["h"] and qs == r["qs"] and len(result) == r["n"],
        )

    trials = []
    for rep in range(4):
        items = read(D / "timed.json")
        random.Random(10001 + rep).shuffle(items)
        for k in [NEW, OLD] if rep % 2 else [OLD, NEW]:
            warm = [measure(r, k) for r in items[:5]]
            hot = [measure(r, k) for r in items]
            trials.append(
                dict(
                    rep=rep,
                    path=k,
                    warm=warm,
                    hot=hot,
                    allocated=torch.mps.current_allocated_memory(),
                    driver=torch.mps.driver_allocated_memory(),
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
            print(
                rep,
                k,
                round(sum(r["ms"] for r in hot)),
                sum(not r["aligned"] for r in hot),
                flush=True,
            )
    write(
        D / "timing.json",
        dict(
            lock=sha(D / "lock.json"),
            device=reader.device,
            dtype=reader.dtype,
            load=reader.load,
            trials=trials,
        ),
    )


if __name__ == "__main__":
    main()
