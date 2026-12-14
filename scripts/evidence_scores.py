"""Family-paired contrasts and serial timing audits for rounds 38--40."""

from collections import Counter
import sys
import numpy as np
from r31_coverage import digest, group, require, sha, save, read, LABELS
from r35_score import draws
from r36_report import pairs
from evidence_study import SEEDS, expand, context, verify, folder
from enterprise_router.protocol import nearest_rank_percentile as pct


def counts(rows, acts, paired):
    out = pairs(rows, acts) if paired else {}
    for family, ids in group(range(len(rows)), lambda i: rows[i]["family"]).items():
        v = out.setdefault(family, {})

        def add(k, hit):
            item = v.setdefault(k, [0, 0])
            item[0] += int(hit)
            item[1] += 1

        for req in group(ids, lambda i: rows[i]["request"]).values():
            ok = True
            for i in req:
                r = rows[i]
                hit = acts[i] == r["action"]
                ok &= hit
                add("factor_" + r["factor"], hit)
                add("execution_" + r["execution"], hit)
                if not paired:
                    add("item", hit)
                    if r["action"] == "retrieve":
                        add("retrieve_skip", acts[i] == "skip")
                if r["oracle"]:
                    add("has_evidence", hit)
                else:
                    add("no_evidence", hit)
            if not paired:
                add("exact", ok)
    return out


def summarize(raw):
    out = {}
    for metric in sorted({k for f in raw["F42"].values() for k in f}):
        fams = sorted(f for f, c in raw["F42"].items() if metric in c)
        m = {k: np.asarray([v[f][metric] for f in fams]) for k, v in raw.items()}
        d = m["F42"][:, 1]
        require(all(np.array_equal(z[:, 1], d) for z in m.values()), "denom")
        arms = sorted({k[:-2] for k in m})
        values = {
            a: np.stack([m[a + str(s)][:, 0] for s in SEEDS]).mean(0) for a in arms
        }
        means = {a: float(v.sum() / d.sum()) for a, v in values.items()}
        info = dict(
            n=int(d.sum()),
            families=len(d),
            means=means,
            events={k: int(v[:, 0].sum()) for k, v in m.items()},
            delta=means["L"] - means["F"],
        )
        if len(d) >= 30:
            ix = draws(len(d))
            stats = (values["L"] - values["F"])[ix].sum(1) / d[ix].sum(1)
            require(np.isfinite(stats).all(), "draws")
            info["ci"] = np.quantile(stats, [0.025, 0.975]).tolist()
        out[metric] = info
    return out


def timings(n, root, rows, methods):
    out = {}
    by_req = group(range(len(rows)), lambda i: rows[i]["request"])
    ids = list(dict.fromkeys(r["request"] for r in rows))
    first = {}
    for uid in ids:
        r = rows[by_req[uid][0]]
        first.setdefault((r["family"], r["width"]), uid)
    orders = {}
    for arm in ("F", "L"):
        runs = []
        for rep in range(3 if n == 40 else 1):
            path = root / f"timing-{arm}-{rep}.json"
            data = read(path)
            require(
                data["lock"] == sha(root / "lock.json")
                and data["key"] == arm
                and data["rep"] == rep
                and len(data["warm"]) == 4,
                "timing",
            )
            hot = data["hot"]
            seq = [r["id"] for r in hot]
            require(
                sorted(seq) == sorted(first.values())
                and orders.setdefault(rep, seq) == seq,
                "order",
            )
            bins = {}
            for width, cases in group(hot, lambda t: t["n"]).items():
                times = [t["ms"] for t in cases]
                h = pct(times, 0.95)
                correct = drift = 0
                for t in cases:
                    idx = by_req[t["id"]]
                    correct += int(
                        t["aligned"]
                        and t["actions"] == [rows[i]["action"] for i in idx]
                    )
                    drift += int(
                        t["actions"] != [methods[arm + "42"]["actions"][i] for i in idx]
                    )
                bins[width] = dict(
                    n=len(cases),
                    p50=pct(times, 0.50),
                    p95=h,
                    p99=pct(times, 0.99),
                    ok=h <= {1: 60, 2: 125, 4: 245, 8: 760}[width],
                    correct=correct,
                    drift=drift,
                    unaligned=sum(not t["aligned"] for t in cases),
                    failures=sum(bool(t["reason"]) for t in cases),
                )
            runs.append(
                dict(
                    sha=sha(path),
                    load_s=data["load_s"],
                    first=data["cold"]["ms"],
                    qps=len(hot) * 1000 / sum(t["ms"] for t in hot),
                    bins=bins,
                    rss=data["rss"],
                    driver=max(t["driver"] for t in hot),
                )
            )
        out[arm] = runs
    return out


def main(n):
    root = folder(n)
    rows = expand(verify(n))
    run = read(root / "predictions.json")
    require(
        run["lock"] == sha(root / "lock.json") and run["rows"] == digest(rows),
        "score drift",
    )
    methods = run["methods"]
    panels = {}
    for label, ix in group(
        range(len(rows)),
        lambda i: ("short" if rows[i]["width"] == 1 else "long")
        if n == 38
        else str(rows[i]["width"]),
    ).items():
        sub = [rows[i] for i in ix]
        selected = Counter()
        for r in sub:
            actual = context(r, "L")
            ideal = r["oracle"]
            selected[
                "right"
                if actual == ideal and ideal
                else "empty_ok"
                if actual == ideal
                else "false"
                if not ideal
                else "miss"
                if not actual
                else "wrong"
            ] += 1
        raw = {}
        extra = {}
        for key, rec in methods.items():
            reverse = "rev" in key
            if reverse and label != "8":
                continue
            ids = list(range(len(sub))) if reverse else ix
            a = [rec["actions"][i] for i in ids]
            p = np.array([rec["prob"][i] for i in ids])
            require(
                np.allclose(p.sum(1), 1, atol=2e-7, rtol=0)
                and np.isfinite(p).all()
                and (p >= 0).all()
                and [LABELS[j] for j in p.argmax(1)] == a,
                "prob",
            )
            raw[key] = counts(sub, a, n == 38)
            original = methods[key[0] + key[-2:]]["actions"]
            truth = [r["action"] for r in sub]
            stats = dict(
                order_changes=sum(v != original[i] for v, i in zip(a, ix, strict=True)),
                confusion=Counter(r + ">" + t for r, t in zip(truth, a)),
            )
            if n != 38:
                ref = {
                    r["q"]: original[i] for i, r in enumerate(rows) if r["width"] == 1
                }
                stats["vs_single"] = Counter(
                    str(int(ref[r["q"]] == r["action"])) + str(int(t == r["action"]))
                    for r, t in zip(sub, a)
                )
            extra[key] = stats
        panels[label] = dict(selection=selected, metrics=summarize(raw), extra=extra)
        save(root / f"families-{label}.json", raw)
    times = timings(n, root, rows, methods)
    criteria = {}
    if n == 40:
        m = panels["8"]["metrics"]
        criteria = dict(
            exact=m["exact"]["delta"] > 0,
            item=m["item"]["delta"] >= 0,
            clarify=m["execution_clarify"]["delta"] >= 0,
            mis_skip=m["retrieve_skip"]["delta"] <= 0,
            latency=all(b["ok"] for r in times["L"] for b in r["bins"].values()),
        )
    save(
        root / "results.json",
        dict(
            panels=panels,
            timings=times,
            criteria=criteria,
            predictions=sha(root / "predictions.json"),
        ),
    )
    for k, v in panels.items():
        print(n, k, v["metrics"]["exact"]["means"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
