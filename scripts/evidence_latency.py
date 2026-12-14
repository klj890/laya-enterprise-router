"""Real numbered-list projection and routing, single resident MPS worker."""

import random
import sys
import resource
import platform
from time import perf_counter
from datetime import datetime, timezone
import torch
from r31_coverage import read, save, sha, require, EV
from r37_fit import head
from evidence_study import folder, verify, choose
from r32_vectors import model
from r34_benchmark import split_input, encode, joint


def run(n, key, rep):
    torch.set_num_threads(2)
    R = folder(n)
    requests = verify(n)
    require(key in ("F", "L") and rep in range(3 if n == 40 else 1), "schedule")
    dest = R / f"timing-{key}-{rep}.json"
    require(not dest.exists(), "existing timing")
    work = []
    seen = set()
    for r in requests:
        unit = (r["family"], len(r["tasks"]))
        if unit in seen:
            continue
        seen.add(unit)
        qs = [t["q"] for t in r["tasks"]]
        current = (
            qs[0]
            if len(qs) == 1
            else "\n".join(f"{i}. {q}" for i, q in enumerate(qs, 1))
        )
        state = [dict(role="user", content=v) for v in (r["history"], current) if v]
        work.append((r["id"], state, [(q, r["history"]) for q in qs]))
    constant = set(
        read(EV / "context-dispatch-2026-12-12/results.json")["ignored_constant_lines"]
    )
    start = datetime.now(timezone.utc).isoformat()
    t = perf_counter()
    agent = model()
    agent.model.encoder.eval()
    h = head("C42")
    torch.mps.synchronize()
    load_s = perf_counter() - t

    def measure(data):
        uid, state, expected = data
        batches = []
        begin = perf_counter()
        pairs, tasks, reason = split_input(state, agent.tok, constant)
        projected = [(q, choose(q, hist)) for q, hist in pairs] if key == "L" else pairs
        after = perf_counter()
        try:
            out = (
                joint(h, "M0", projected, "reuse", lambda b: encode(agent, b, batches))
                if pairs
                else []
            )
        except ValueError as exc:
            if str(exc) != "oversize":
                raise
            out = []
            reason = "oversize"
        a = [v for v, present in out]
        merged = next(
            (v for v in ("retrieve", "clarify", "skip") if v in a), "unsupported"
        )
        torch.mps.synchronize()
        end = perf_counter()
        return dict(
            id=uid,
            n=len(expected),
            ms=(end - begin) * 1000,
            split_ms=(after - begin) * 1000,
            actions=a,
            merged=merged,
            reason=reason,
            aligned=pairs == expected,
            batches=batches,
            driver=torch.mps.driver_allocated_memory(),
            spans=[t["source_span"] for t in tasks],
        )

    warm = [measure(i) for i in work[:5]]
    random.Random(n * 100 + 2 + rep).shuffle(work)
    hot = [measure(item) for item in work]
    save(
        dest,
        dict(
            start=start,
            key=key,
            rep=rep,
            code=sha(__file__),
            lock=sha(R / "lock.json"),
            load_s=load_s,
            cold=warm[0],
            warm=warm[1:],
            hot=hot,
            platform=platform.platform(),
            device="MPS FP32, CPU FP32",
            threads=torch.get_num_threads(),
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(
        key,
        rep,
        len(hot),
        sum(not r["aligned"] for r in hot),
        sum(r["ms"] for r in hot) / 1000,
        flush=True,
    )


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
