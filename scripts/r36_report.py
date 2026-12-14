"""R36 paired family analysis, static scores only. Never fits or selects a model."""

from collections import Counter, defaultdict
from itertools import combinations
import numpy as np
from r31_coverage import group, sha, read, save, require, EV, OUT, digest
from r36_study import verify_lock, regression, fresh, R, SEEDS, ARMS
from r35_score import score, draws
from enterprise_router.protocol import nearest_rank_percentile as pct


def pairs(rows, acts):
    families = group(range(len(rows)), lambda i: rows[i]["family"])
    y = [r["action"] for r in rows]
    hits = [a == b for a, b in zip(acts, y, strict=True)]
    groups = {}
    for fam, ix in families.items():
        reqs = list(group(ix, lambda i: rows[i]["request"]).values())
        counts = defaultdict(lambda: [0, 0])

        def add(k, b):
            counts[k][0] += int(b)
            counts[k][1] += 1

        for u in reqs:
            add("exact", all(hits[i] for i in u))
            for i in u:
                add("item", hits[i])
                add(f"value_{rows[i]['has_value']}_valid_{rows[i]['valid']}", hits[i])
                if y[i] == "retrieve":
                    add("retrieve_skip", acts[i] == "skip")
        for u, v in combinations(reqs, 2):
            require(
                [rows[i]["q"] for i in u] == [rows[i]["q"] for i in v],
                "different tasks",
            )
            d = sum(y[i] != y[j] for i, j in zip(u, v))
            mode = ["zero", "one", "multi"][min(d, 2)]
            add("pair_" + mode, all(hits[i] for i in u + v))
            for i, j in zip(u, v):
                k = "switch" if y[i] != y[j] else "keep"
                both = hits[i] and hits[j]
                add(k, both)
                add(k + "_changed", acts[i] != acts[j])
                add(mode + "_" + k, both)
                add(y[i] + ">" + y[j], both)
                if y[i] != y[j] and "retrieve" in (y[i], y[j]):
                    add("retrieve_switch", both)
                    add(
                        "retrieve_recovered", hits[i] if y[i] == "retrieve" else hits[j]
                    )
        groups[fam] = dict(counts)
    return groups


def paired_summary(raw):
    names = sorted({k for v in raw["A42"].values() for k in v})
    out = {}
    for name in names:
        families = sorted(f for f, v in raw["A42"].items() if name in v)
        values = {
            k: np.asarray([m[f][name] for f in families], dtype=float)
            for k, m in raw.items()
        }
        denom = values["A42"][:, 1]
        require(
            all(np.array_equal(denom, x[:, 1]) for x in values.values()), "denominator"
        )
        by = {k: int(x[:, 0].sum()) for k, x in values.items()}
        totals = {
            arm: np.stack([values[arm + str(seed)][:, 0] for seed in SEEDS]).mean(0)
            for arm in ARMS
        }
        n = int(denom.sum())
        means = {arm: float(x.sum() / n) for arm, x in totals.items()}
        r = dict(
            n=n,
            families=len(families),
            correct=by,
            means=means,
            delta=means["B"] - means["A"],
            interaction=means["B"] - means["S"] - means["L"] + means["A"],
        )
        if len(families) >= 30:
            idx = draws(len(families))
            samples = (totals["B"] - totals["A"])[idx].sum(1) / denom[idx].sum(1)
            require(np.isfinite(samples).sum() >= 9500, "interval")
            r["delta_ci"] = np.quantile(samples, [0.025, 0.975]).tolist()
        out[name] = r
    return out


def regression_reference(dev, reg, actual):
    ref = read(EV / "r33-models/extended-predictions.json")
    second = read(EV / "r35-confirmation/predictions.json")
    last = read(EV / "history-supplement/supplement.json")["predictions"]
    expected = ref["actions"]["M0"] + second["actions"]["M0"] + last["actions"]["M0"]
    require(
        ref["ids"] + second["ids"] + last["ids"] == [r["id"] for r in dev + reg],
        "old order",
    )
    return [
        r["id"]
        for r, a, b in zip(dev + reg, expected, actual[: len(expected)], strict=True)
        if a != b
    ]


def analyze():
    verify_lock()
    dev = [
        r
        for k, rs in read(OUT / "development.json").items()
        if k != "direct"
        for r in rs
    ]
    reg = regression()
    blind = fresh("validation")
    rows = dev + reg + blind
    run = read(R / "predictions.json")
    require(
        run["lock"] == sha(R / "lock.json")
        and run["rows"] == digest(rows)
        and run["ids"] == [r["id"] for r in rows],
        "prediction drift",
    )
    methods = run["methods"]
    changed = regression_reference(dev, reg, methods["A42"]["actions"])
    sizes = Counter(r["request"] for r in blind)

    def panel(i):
        r = rows[i]
        if r["source"] != "R36":
            return r["source"]
        return "new_short" if sizes[r["request"]] == 1 else "new_long"

    summaries = {}
    details = {}
    external = read(EV / "r32-controls/public.json")["stats"]
    for name, ix in group(range(len(rows)), panel).items():
        sub = [rows[i] for i in ix]
        stats = {}
        raw = {}
        for key, entry in methods.items():
            a = [entry["actions"][i] for i in ix]
            ref = [methods["A" + key[1:]]["actions"][i] for i in ix]
            stats[key] = score(sub, a, ref, [entry["prob"][i] for i in ix])
            if name in external:
                hit = {r["request"]: r["action"] == t for r, t in zip(sub, a)}
                edges = external[name]["pairs"]
                stats[key]["strict_both"] = [
                    sum(hit[u] and hit[v] for u, v in edges),
                    len(edges),
                ]
            if name in ("new_short", "new_long"):
                raw[key] = pairs(sub, a)
        details[name] = stats
        print(name, [stats[k]["requests"]["overall"]["correct"] for k in methods])
        if raw:
            summaries[name] = paired_summary(raw)
            save(R / (name + "-paired.json"), raw)
    d = summaries["new_long"]
    fixed = {
        a: sum(details["independent"][a + str(seed)]["fixed"][0] for seed in SEEDS)
        for a in ARMS
    }
    passes = dict(
        switch=d["switch"]["delta"] > 0,
        keep=d["keep"]["delta"] >= 0,
        exact=d["exact"]["delta"] >= 0,
        fixed=fixed["B"] >= fixed["A"],
    )
    save(
        R / "results.json",
        dict(
            code=sha(__file__),
            predictions_sha=sha(R / "predictions.json"),
            archive_drift=changed,
            panels=details,
            paired=summaries,
            old_fixed_sum=fixed,
            criteria=passes,
        ),
    )


def timings():
    verify_lock()
    preds = read(R / "predictions.json")
    val = fresh("validation")
    reqs = group(val, lambda r: r["request"])
    order = {}
    benchmark = {}
    for key in ("A42", "B42"):
        expected = preds["methods"][key]["actions"][-len(val) :]
        by_id = {r["id"]: a for r, a in zip(val, expected, strict=True)}
        runs = []
        for rep in range(3):
            path = R / f"timing-{key}-{rep}.json"
            run = read(path)
            hot = run["hot"]
            require(
                run["lock"] == sha(R / "lock.json")
                and run["key"] == key
                and run["rep"] == rep,
                "run identity",
            )
            ids = [r["id"] for r in hot]
            require(
                len(hot) == len(reqs)
                and set(reqs) == set(ids)
                and order.setdefault(rep, ids) == ids,
                "requests",
            )
            for t in hot:
                target = reqs[t["id"]]
                t["drift"] = [by_id[r["id"]] for r in target] != t["actions"]
                t["correct"] = (
                    t["actions"] == [r["action"] for r in target] and t["aligned"]
                )
            bins = {}
            for k, v in group(hot, lambda t: t["n"]).items():
                t = [a["ms"] for a in v]
                bins[k] = dict(
                    n=len(t),
                    p50=pct(t, 0.5),
                    p95=pct(t, 0.95),
                    p99=pct(t, 0.99),
                    maximum=max(t),
                    qps=1000 * len(t) / sum(t),
                    correct=sum(r["correct"] for r in v),
                )
            runs.append(
                dict(
                    sha=sha(path),
                    load=run["load_s"],
                    first=run["cold"]["ms"],
                    rss=run["rss"],
                    driver=max(t["driver"] for t in hot),
                    mismatches=sum(t["drift"] for t in hot),
                    failures=sum(bool(t["reason"]) for t in hot),
                    projection_drift=sum(not t["aligned"] for t in hot),
                    qps=1000 * len(hot) / sum(t["ms"] for t in hot),
                    bins=bins,
                )
            )
        budget = {1: 60, 2: 125, 4: 245, 8: 760}
        benchmark[key] = dict(
            runs=runs,
            worst=max(x["bins"][k]["p95"] / b for k, b in budget.items() for x in runs),
        )
    save(R / "timings.json", benchmark)


if __name__ == "__main__":
    analyze()
    timings()
