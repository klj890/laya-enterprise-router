"""Rebuild timing summaries, retaining all processes and request denominators."""

from r31_coverage import read, save, require, sha, EV, ROOT, group
from enterprise_router.protocol import nearest_rank_percentile as pct
from collections import Counter
import sys
from statistics import median

DIR = EV / "r34-timing"
FINAL = EV / "r35-confirmation"
BUDGETS = {1: 60, 2: 125, 4: 245, 8: 760}


def detail(v):
    t = [r["ms"] for r in v]
    batches = [b for r in v for b in r["batches"]]
    return dict(
        n=len(v),
        p50=pct(t, 0.5),
        p95=pct(t, 0.95),
        p99=pct(t, 0.99),
        slowest=max(t),
        seconds=sum(t) / 1000,
        qps=len(t) * 1000 / sum(t),
        tasks_per_s=sum(r["n"] for r in v) * 1000 / sum(t),
        calls=len(batches),
        sequences=sum(b[0] for b in batches),
        tokens=sum(b[1] for b in batches),
        padded=sum(b[2] for b in batches),
        failed=sum(bool(r["reason"]) for r in v),
        projection_mismatches=sum(not r["aligned"] for r in v),
    )


def report(part, arms):
    directory = DIR if part == "dev" else FINAL
    reference = None
    totals = {}
    proc = set()
    groups = {}
    for arm in arms:
        obs = []
        for rep in range(3):
            p = directory / f"{arm}-{rep}.json"
            raw = read(p)
            require(
                (raw["arm"], raw["rep"], raw["part"], raw["code"])
                == (arm, rep, part, sha(ROOT / "scripts/r34_benchmark.py")),
                "metadata",
            )
            require(raw["pid"] not in proc, "process reuse")
            proc.add(raw["pid"])
            rows = raw["hot"]
            require(
                len(rows)
                == len({r["id"] for r in rows})
                == (392 if part == "dev" else 810),
                "incomplete",
            )
            groups.setdefault(rep, [r["id"] for r in rows])
            require(groups[rep] == [r["id"] for r in rows], "order")
            if reference is None:
                reference = {r["id"]: r["actions"] for r in rows}
            drift = sum(r["actions"] != reference[r["id"]] for r in rows)
            panels = group(rows, lambda r: r["panel"])
            buckets = group(rows, lambda r: r["n"])
            stats = {n: detail(v) for n, v in buckets.items()}
            separate = {
                k: {n: detail(g) for n, g in group(v, lambda r: r["n"]).items()}
                for k, v in panels.items()
            }
            concurrent = {}
            for c, v in raw["concurrency"].items():
                concurrent[c] = {
                    k: pct([t[k] for t in v], 0.95)
                    for k in ["total_ms", "wait_ms", "service_ms"]
                }
                concurrent[c]["qps"] = 1000 * len(v) / sum(t["service_ms"] for t in v)
                concurrent[c]["drift"] = sum(
                    t["actions"]
                    != next(r["actions"] for r in rows if r["id"] == t["id"])
                    for t in v
                )
            obs.append(
                dict(
                    sha=sha(p),
                    load_s=raw["load_s"],
                    cold_ms=raw["cold"]["ms"],
                    rss=raw["rss_bytes"],
                    sampled_driver=max(r["driver"] for r in rows),
                    drift=drift,
                    all=detail(rows),
                    bins=stats,
                    panels={k: detail(v) for k, v in panels.items()},
                    by_panel=separate,
                    queue=concurrent,
                    failures=Counter(r["reason"] for r in rows if r["reason"]),
                )
            )
        tails = {n: [r["bins"][n]["p95"] for r in obs] for n in BUDGETS}
        worst = max(max(t) / BUDGETS[k] for k, t in tails.items())
        totals[arm] = dict(
            runs=obs,
            p95=tails,
            median={k: median(v) for k, v in tails.items()},
            rho=worst,
            worst_source_ratio=max(
                d["p95"] / BUDGETS[k]
                for z in obs
                for stats in z["by_panel"].values()
                for k, d in stats.items()
            ),
            drift=sum(r["drift"] for r in obs),
            qps=[r["all"]["qps"] for r in obs],
        )
        print(
            arm,
            [[round(x, 1) for x in t] for t in tails.values()],
            round(worst, 3),
            totals[arm]["drift"],
            [round(x, 2) for x in totals[arm]["qps"]],
        )
    return totals


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "W":
        save(DIR / "W.json", report("dev", ["eager", "lazy", "hybrid"]))
    elif phase == "M":
        save(DIR / "M.json", report("dev", ["double", "reuse", "bucket", "route"]))
    elif phase == "final":
        save(FINAL / "timings.json", report("validation", ["reuse", "route"]))
    else:
        raise ValueError(phase)
