"""Serialized online research replay. No cross-request reuse of activations."""

import random
import sys
import resource
import math
from datetime import datetime, timezone
from time import perf_counter
import torch
from r41_cases import (
    EV,
    save,
    read,
    requests,
    display,
    require,
    route,
    group,
    digest,
    sha,
)
from r34_benchmark import split_input, states, encode, inputs
from r42_vectors import constant
from r32_vectors import model
from r43_heads import restore, predict, make_x, act
from r44_selector import choose, probs, pair_feature
from evidence_study import choose as lexical


def workload(dev):
    work = []
    for s in ["dev"] if dev else ["A", "B"]:
        seen = set()
        for r in requests(s):
            if r["kind"] != "system":
                continue
            key = (r["domain"], len(r["tasks"]))
            if dev and sum(x[:2] == key for x in seen) >= 4:
                continue
            if dev and (*key, r["family"]) in seen:
                continue
            seen.add((*key, r["family"]))
            ref = [(t["q"], "\n".join(r["frags"])) for t in r["tasks"]]
            work.append((r["id"], str(len(ref)), ref, display(r)))
    if not dev:
        work.extend(r for r in inputs("dev") if r[1] == "short")
    return work


def decide(agent, head, selector, arm, pairs, mode, logs):
    bank = {}

    def run(keys):
        if mode == "reuse":
            keys = [k for k in dict.fromkeys(keys) if k not in bank]
        if keys:
            bank.update(
                zip(keys, encode(agent, [states(*k) for k in keys], logs), strict=True)
            )

    rows = [dict(q=q) for q, h in pairs]
    qs = [(q,) for q, h in pairs]
    if arm == "SM":
        parts = [h.splitlines() for q, h in pairs]
        run(qs + [(f,) for fs in parts for f in fs if f])
        hs = []
        for (q, _), fs in zip(pairs, parts, strict=True):
            fs = [f for f in fs if f]
            scores = probs(selector["model"], [pair_feature(q, f, bank) for f in fs])
            hs.append(
                "\n".join(fs[j] for j in choose(scores, selector["threshold"], 2))
            )
    else:
        hs = [lexical(q, h) for q, h in pairs]
    run(
        (qs if arm == "LA" else [])
        + [(h,) for h in hs if h]
        + [(h, r["q"]) for h, r in zip(hs, rows, strict=True) if h]
    )
    p = predict(head, make_x(rows, bank, hs))
    return [act(t) for t in p], p


def summarize(items):
    ans = {}
    for k, g in group(items, lambda r: r["panel"]).items():
        ms = sorted(r["ms"] for r in g)
        counts = [b for r in g for b in r["logs"]]
        ans[k] = dict(
            n=len(g),
            quantiles=[ms[math.ceil(q * len(g)) - 1] for q in (0.5, 0.95, 0.99, 1)],
            qps=1000 * len(g) / sum(ms),
            failed=sum(bool(r["reason"]) for r in g),
            alignment_errors=sum(not r["aligned"] for r in g),
            rows_tokens_padded=[sum(b[i] for b in counts) for i in range(3)],
        )
    return ans


def run(phase, arm, mode, rep):
    torch.set_num_threads(2)
    dev = phase == "dev"
    require(
        arm in ("LA", "SM")
        and mode in ("eager", "reuse")
        and phase in ("dev", "confirm"),
        "invalid timing",
    )
    if not dev:
        from r46_lock import verify

        verify()
        require(mode == "reuse" and rep in range(3), "schedule")
    out = EV / ("r45" if dev else "r46") / f"{arm}-{mode}-{rep}.json"
    require(not out.exists(), "exists")
    work = workload(dev)
    const = constant()
    seed = 4601 + rep
    random.Random(seed).shuffle(work)
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    agent = model()
    agent.model.encoder.eval()
    head = restore(arm[1] + "42")
    selector = read(EV / "r44/selector.json") if arm == "SM" else None
    torch.mps.synchronize()
    load = perf_counter() - start

    def measure(item):
        uid, panel, ref, state = item
        logs = []
        ans = []
        p = None
        begin = perf_counter()
        pairs, info, reason = split_input(state, agent.tok, const)
        stage = perf_counter()
        if pairs:
            try:
                ans, p = decide(agent, head, selector, arm, pairs, mode, logs)
            except ValueError as exc:
                if str(exc) != "oversize":
                    raise
                reason = "oversize"
        merged = next(
            (
                k
                for k in ("retrieve", "clarify", "skip")
                if any(route(a) == k for a in ans)
            ),
            "unsupported",
        )
        torch.mps.synchronize()
        end = perf_counter()
        return dict(
            id=uid,
            panel=panel,
            ms=1000 * (end - begin),
            project_ms=1000 * (stage - begin),
            logs=logs,
            actions=ans,
            merged=merged,
            probs=p.tolist() if p is not None else [],
            reason=reason,
            aligned=pairs == ref,
            driver=torch.mps.driver_allocated_memory(),
            spans=[t["source_span"] for t in info],
            dependencies=[t["dependencies"] for t in info],
        )

    warm = [measure(t) for t in work[:5]]
    hot = [measure(t) for t in work]
    summary = summarize(hot)
    save(
        out,
        dict(
            started=started,
            arm=arm,
            mode=mode,
            seed=seed,
            order=digest(work),
            code=sha(__file__),
            threads=torch.get_num_threads(),
            torch=str(torch.__version__),
            device=str(agent.device),
            load_s=load,
            warm=warm,
            hot=hot,
            summary=summary,
            rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            driver_max=max(r["driver"] for r in warm + hot),
        ),
    )
    print(
        out.name,
        round(load, 3),
        {
            k: (r["n"], round(r["quantiles"][1], 2), r["failed"], r["alignment_errors"])
            for k, r in summary.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:4], int(sys.argv[4]))
