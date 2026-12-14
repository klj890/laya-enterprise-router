"""Wall timing after all training. No cache of inputs, vectors or lexical features."""

import random
import gc
import resource
from time import perf_counter
from r103_unified import D, read, write, sha, ARMS, route
from r107_models import Router, init, synchronize, torch
from enterprise_router.long_task import plan_request


def measure(router, r):
    start = perf_counter()
    messages = r["state"]
    q = messages[-1]["content"]
    h = messages[0]["content"] if len(messages) > 1 else ""
    plan = plan_request(q, router.tok)
    qs = [q] if plan["path"] == "short" else [j["text"] for j in plan["tasks"]]
    ready = perf_counter()
    assert plan["status"] != "unsupported" and qs == r["qs"] and h == r["h"], r["id"]
    y, _, cpu = router.predict([(h, x) for x in qs])
    a = [route(v) for v in y]
    combined = "R" if "R" in a else "C" if "C" in a else "S"
    synchronize("mps")
    end = perf_counter()
    return dict(
        id=r["id"],
        n=r["n"],
        ms=1000 * (end - start),
        plan=1000 * (ready - start),
        readout=cpu,
        y=y,
        combined=combined,
        calls=1,
    )


def main():
    init()
    data = read(D / "timed.json")
    orders = [ARMS, ARMS[::-1], ARMS[4:] + ARMS[:4]]
    trials = []
    for rep, order in enumerate(orders):
        work = data.copy()
        random.Random(11000 + rep).shuffle(work)
        for k in order:
            gc.collect()
            torch.mps.empty_cache()
            r = Router(k)
            first = measure(r, data[0])
            warm = [measure(r, item) for item in work[:6]]
            hot = [measure(r, item) for item in work]
            trials.append(
                dict(
                    k=k,
                    rep=rep,
                    load_s=r.load,
                    first=first,
                    warm=warm,
                    hot=hot,
                    allocated=torch.mps.current_allocated_memory(),
                    driver=torch.mps.driver_allocated_memory(),
                    peak_rss_process=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
            print(
                rep,
                k,
                round(r.load, 2),
                round(first["ms"], 2),
                round(sum(x["ms"] for x in hot)),
                flush=True,
            )
            del r
            write(
                D / "timing.json",
                dict(
                    lock=sha(D / "lock.json"), device="mps", dtype="fp32", trials=trials
                ),
            )


if __name__ == "__main__":
    main()
