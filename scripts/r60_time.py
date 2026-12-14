"""Repeated single-request end-to-end routing diagnostic."""

import random
import resource
from time import perf_counter
import torch
from enterprise_router.long_task import plan_request
from r48_reader import Reader, keys, views, sync, state
from r49_heads import actions
from r53_features import lexical, design
from r54_panel import D
from r52_evaluate import read, write, sha
from r59_predict import infer, load_heads, verify


def dispatch(qs, h, k, reader, head):
    rows = [dict(q=q, h=h) for q in qs]
    if k == "B":
        texts = list(dict.fromkeys(s for r in rows for s in keys(r) if s))
        z = views(rows, dict(zip(texts, reader.encode(texts)[0], strict=True)))
    else:
        features = lexical(rows)
        q = reader.encode([state([s]) for s in qs])[0] if k == "plus" else None
        z = design(k, q, features)
    return actions(infer(head, z)).tolist()


def main():
    verify()
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    reader = Reader("B", "mps")
    heads = {
        k.split("-")[0]: v
        for k, v in load_heads().items()
        if k in ("B-42", "L-8-42", "plus-8-42")
    }

    def one(r, k):
        reader.sizes.clear()
        messages = r["state"]
        last = messages[-1]["content"]
        t = perf_counter()
        plan = plan_request(last, reader.tok)
        qs = [last] if plan["path"] == "short" else [s["text"] for s in plan["tasks"]]
        h = messages[0]["content"] if len(messages) > 1 else ""
        v = (
            dispatch(qs, h, k, reader, heads[k])
            if qs and plan["status"] != "unsupported"
            else []
        )
        action = (
            "retrieve"
            if 0 in v
            else "clarify"
            if 3 in v
            else "skip"
            if v
            else "unsupported"
        )
        if k != "L":
            sync()
        ms = (perf_counter() - t) * 1000
        return dict(
            id=r["id"],
            n=r["n"],
            aligned=qs == r["qs"] and h == r["h"] and len(v) == r["n"],
            actions=v,
            merged=action,
            ms=ms,
            sizes=list(reader.sizes),
        )

    trials = []
    for rep, order in enumerate(
        [["B", "plus", "L"], ["plus", "L", "B"], ["L", "B", "plus"]]
    ):
        items = read(D / "timed.json")
        random.Random(6060 + rep).shuffle(items)
        for k in order:
            warm = [one(r, k) for r in items[:5]]
            hot = [one(r, k) for r in items]
            record = dict(
                rep=rep,
                path=k,
                warm=warm,
                hot=hot,
                mps_allocated=torch.mps.current_allocated_memory(),
                mps_driver=torch.mps.driver_allocated_memory(),
                rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            trials.append(record)
            print(
                rep,
                k,
                round(sum(t["ms"] for t in hot)),
                sum(not t["aligned"] for t in hot),
                flush=True,
            )
    write(
        D / "timing.json",
        dict(
            device=reader.device,
            dtype=reader.dtype,
            load=reader.load,
            lock=sha(D / "lock.json"),
            trials=trials,
        ),
    )


if __name__ == "__main__":
    main()
