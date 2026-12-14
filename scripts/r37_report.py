"""R37 only scores the frozen predictions; no arm or threshold selection."""

from collections import Counter
import numpy as np
from r31_coverage import group, sha, read, save, require, EV, digest
from r37_study import verify_lock, previous, fresh
from r37_fit import SEEDS, ARMS, R
from r35_score import score, draws
from r36_report import pairs
from enterprise_router.protocol import nearest_rank_percentile as pct


def paired_summary(raw):
    names = sorted({k for v in raw["C42"].values() for k in v})
    out = {}
    for name in names:
        families = sorted(f for f, v in raw["C42"].items() if name in v)
        values = {
            k: np.asarray([m[f][name] for f in families], dtype=float)
            for k, m in raw.items()
        }
        denom = values["C42"][:, 1]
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
            delta=means["J"] - means["C"],
            replay_delta=means["J"] - means["R"],
            interaction=means["J"] - means["P"] - means["K"] + means["C"],
        )
        if len(families) >= 30:
            idx = draws(len(families))
            samples = (totals["J"] - totals["C"])[idx].sum(1) / denom[idx].sum(1)
            require(np.isfinite(samples).sum() >= 9500, "interval")
            r["delta_ci"] = np.quantile(samples, [0.025, 0.975]).tolist()
        out[name] = r
    return out


def analyze():
    verify_lock()
    old, _ = previous()
    blind = fresh()
    rows = old + blind
    run = read(R / "predictions.json")
    require(
        run["lock"] == sha(R / "lock.json")
        and run["rows"] == digest(rows)
        and run["ids"] == [r["id"] for r in rows],
        "prediction drift",
    )
    methods = run["methods"]

    sizes = Counter(r["request"] for r in rows if r["source"] in ("R36", "R37"))

    def panel(i):
        r = rows[i]
        if r["source"] not in ("R36", "R37"):
            return r["source"]
        return r["source"] + ("_short" if sizes[r["request"]] == 1 else "_long")

    summaries = {}
    details = {}
    external = read(EV / "r32-controls/public.json")["stats"]
    for name, ix in group(range(len(rows)), panel).items():
        sub = [rows[i] for i in ix]
        stats = {}
        raw = {}
        for key, entry in methods.items():
            a = [entry["actions"][i] for i in ix]
            ref = [methods["C" + key[1:]]["actions"][i] for i in ix]
            stats[key] = score(sub, a, ref, [entry["prob"][i] for i in ix])
            if name in external:
                hit = {r["request"]: r["action"] == t for r, t in zip(sub, a)}
                edges = external[name]["pairs"]
                stats[key]["strict_both"] = [
                    sum(hit[u] and hit[v] for u, v in edges),
                    len(edges),
                ]
            if name in ("R37_short", "R37_long", "R36_short", "R36_long"):
                raw[key] = pairs(sub, a)
                if name.startswith("R37"):
                    for r, action in zip(sub, a, strict=True):
                        bucket = r["factor"]
                        fam = raw[key][r["family"]]
                        value = fam.setdefault("factor_" + bucket, [0, 0])
                        value[0] += int(action == r["action"])
                        value[1] += 1
        details[name] = stats
        print(name, [stats[k]["requests"]["overall"]["correct"] for k in methods])
        if raw:
            summaries[name] = paired_summary(raw)
            save(R / (name + "-paired.json"), raw)

    main = summaries["R37_long"]
    risa = {
        a: sum(details["risa"][a + str(seed)]["strict_both"][0] for seed in SEEDS)
        for a in ARMS
    }
    passes = {k: main[k]["delta"] >= 0 for k in ("keep", "multi_keep", "exact")}
    passes.update(switch=main["switch"]["delta"] > 0, risa=risa["J"] >= risa["C"])
    save(
        R / "results.json",
        dict(
            code=sha(__file__),
            predictions_sha=sha(R / "predictions.json"),
            panels=details,
            paired=summaries,
            risa_sum=risa,
            criteria=passes,
        ),
    )


def timings():
    verify_lock()
    preds = read(R / "predictions.json")
    val = fresh()
    reqs = group(val, lambda r: r["request"])
    order = {}
    benchmark = {}
    for key in ("C42", "J42"):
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
