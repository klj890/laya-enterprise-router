"""Compare single and two-stage decision paths with both readers resident."""

import random
import resource
from time import perf_counter
from datetime import datetime, timezone
import numpy as np
import torch
from long_task import plan_request
from r48_reader import OUT, Reader, keys, views, read, save, sync, sha
from r49_heads import restore, infer, actions, combine, temp


def dispatch(rows, reader, head, config):
    texts = list(dict.fromkeys(s for r in rows for s in keys(r) if s))
    x, _ = reader.encode(texts)
    features = views(rows, dict(zip(texts, x, strict=True)))
    p = infer("chain", head, features)
    review = bool(
        np.any((1 - temp(combine(p), config["T"]) <= config["q"]).sum(1) != 1)
    )
    return actions(p).tolist(), review


def main():
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    readers = {a: Reader(a, "cuda") for a in "BV"}
    rec = {a: read(OUT / (a + "-fit.json"))["models"][a + "-chain-8-42"] for a in "BV"}
    heads = {a: restore(a + "-chain-8-42", rec[a]) for a in "BV"}
    work = read("timed.json")
    assert len(work) == 64

    def measure(k, item):
        state = item["state"]
        for a in readers.values():
            a.sizes.clear()
        t = perf_counter()
        plan = plan_request(state[-1]["content"], readers["B"].tok)
        qs = (
            [state[-1]["content"]]
            if plan["path"] == "short"
            else [v["text"] for v in plan["tasks"]]
        )
        h = state[0]["content"] if len(state) > 1 else ""
        rows = [dict(q=q, h=h) for q in qs]
        escalated = False
        ans = []
        if rows and plan["status"] != "unsupported":
            a = k[0]
            ans, flag = dispatch(rows, readers[a], heads[a], rec[a]["cal"])
            if k == "BV" and flag:
                escalated = True
                ans, _ = dispatch(rows, readers["V"], heads["V"], rec["V"]["cal"])
        merged = (
            "retrieve"
            if 0 in ans
            else "clarify"
            if 3 in ans
            else "skip"
            if ans
            else "unsupported"
        )
        sync()
        ms = (perf_counter() - t) * 1000
        return dict(
            id=item["id"],
            n=item["n"],
            ms=ms,
            actions=ans,
            merged=merged,
            escalated=escalated,
            aligned=qs == item["questions"] and h == item["history"],
            sizes={a: r.sizes.copy() for a, r in readers.items()},
        )

    for rep, order in enumerate([["B", "V", "BV"], ["BV", "V", "B"], ["V", "B", "BV"]]):
        items = work.copy()
        random.Random(5201 + rep).shuffle(items)
        for k in order:
            started = datetime.now(timezone.utc).isoformat()
            warm = [measure(k, x) for x in items[:5]]
            hot = [measure(k, x) for x in items]
            save(
                OUT / f"timing-{k}-{rep}.json",
                dict(
                    started=started,
                    order=order,
                    rep=rep,
                    path=k,
                    load={a: r.load for a, r in readers.items()},
                    rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    peak=torch.cuda.max_memory_allocated(),
                    warm=warm,
                    hot=hot,
                    code=sha(__file__),
                ),
            )
            print(
                rep,
                k,
                round(sum(r["ms"] for r in hot) / 1000, 2),
                sum(not r["aligned"] for r in hot),
                flush=True,
            )


if __name__ == "__main__":
    main()
