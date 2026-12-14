"""Serial, full request path, unlabelled and no cross-request feature caching."""

import gc
import random
import resource
from time import perf_counter
from enterprise_router.long_task import plan_request
from r123_panel import D, verify, read, write, sha, MAIN, BASE
from r126_models import (
    init,
    Reader,
    state,
    clean,
    prior,
    prior_predict,
    weight,
    apply,
    compute,
    actions,
    design,
    infer,
    build,
    synchronize,
    torch,
)


def measure(run, r):
    reader, models, correction, k = run
    t = perf_counter()
    m = r["state"]
    q = m[-1]["content"]
    h = m[0]["content"] if len(m) > 1 else ""
    plan = plan_request(q, reader.tok)
    qs = [q] if plan["path"] == "short" else [j["text"] for j in plan["tasks"]]
    assert plan["status"] != "unsupported" and qs == r["qs"] and r["h"] == h
    pairs = [(h, x) for x in qs]
    texts = [state([clean(x, "scope")]) for x in qs]
    ready = perf_counter()
    vec = reader.encode(texts)[0]
    synchronize("mps")
    enc = perf_counter()
    if k == "R92":
        p = infer(models[0], design("QL", vec, build(pairs, "legacy")))
    else:
        _, p, ev = prior_predict(models, pairs, vec)
        if k == MAIN:
            extra, mask, _ = compute(pairs, ev, ["joint"])
            p = apply(correction, p, ev, extra["joint"], mask)
    y = "".join("RDTC"[j] for j in actions(p))
    merged = "R" if "R" in y else "C" if "C" in y else "S"
    synchronize("mps")
    end = perf_counter()
    return dict(
        id=r["id"],
        source=r["source"],
        n=len(qs),
        y=y,
        merged=merged,
        ms=1000 * (end - t),
        plan=1000 * (ready - t),
        encode=1000 * (enc - ready),
        cpu=1000 * (end - enc),
        calls=1,
        tokens=reader.sizes[-1][1],
    )


def main():
    init()
    verify("eval")
    data = read(D / "timed.json")
    trials = []
    arms = ["R92", BASE, MAIN]
    for rep in range(3):
        work = data.copy()
        random.Random(13100 + rep).shuffle(work)
        for k in arms[rep:] + arms[:rep]:
            gc.collect()
            torch.mps.empty_cache()
            t = perf_counter()
            from r107_models import head

            models = prior() if k != "R92" else (head("R92"), None)
            correction = weight(MAIN, read(D / "fit.json")) if k == MAIN else None
            reader = Reader("B", "mps")
            run = (reader, models, correction, k)
            elapsed = perf_counter() - t
            first = measure(run, data[0])
            warm = [measure(run, r) for r in work[:6]]
            hot = [measure(run, r) for r in work]
            trials.append(
                dict(
                    rep=rep,
                    arm=k,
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
                k, rep, round(elapsed, 2), round(sum(x["ms"] for x in hot)), flush=True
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
            del run, reader


if __name__ == "__main__":
    main()
