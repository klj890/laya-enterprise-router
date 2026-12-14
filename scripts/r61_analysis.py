"""Prespecified family statistics with descriptive ablations and timing."""

import math
import numpy as np
from collections import Counter
from r54_panel import D, SOURCES, inputs, pack, TAGS
from r52_evaluate import labels, group, read, write, sha, SEEDS, E, probability
from r52_audit import unpack, route

PRIMARY = "plus-8-42"
BASE = "B-42"


def responses(s):
    path = D / (s + "-p.npz")
    assert sha(path) == read(D / "inference.json")["hashes"][s]
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def paired(pairs, binary=False):
    vals = np.array([[a, b] for s, d, a, b in pairs], dtype=float)
    delta = vals[:, 1] - vals[:, 0]
    rng = np.random.default_rng(6201)
    draws = np.zeros(10000)
    for _, ix in sorted(group(range(len(pairs)), lambda i: pairs[i][:2]).items()):
        draws += delta[rng.choice(ix, size=(10000, len(ix)), replace=True)].sum(1)
    n = len(delta)
    result = dict(
        n=n,
        means=vals.mean(0).tolist(),
        delta=float(delta.mean()),
        ci=np.quantile(draws / n, [0.025, 0.975]).tolist(),
    )
    if binary:
        w = int(sum(delta > 0))
        lost = int(sum(delta < 0))
        result.update(
            wins=w,
            losses=lost,
            p=min(
                1,
                2
                * sum(math.comb(w + lost, i) for i in range(min(w, lost) + 1))
                / 2 ** (w + lost),
            ),
        )
    return result


def structure(rows):
    base = [i for i, r in enumerate(rows) if r["kind"] == "system" and r["width"] == 8]
    byfam = group(range(len(rows)), lambda i: rows[i]["family"])
    systems = {}
    quad = {}
    for fam, ix in byfam.items():
        dom = rows[ix[0]]["domain"]
        if rows[ix[0]]["kind"] == "quad":
            z = {(rows[i]["row"], rows[i]["col"]): i for i in ix}
            a = next(rows[i]["row"] for i in ix if rows[i]["primary"])
            quad[fam] = (
                dom,
                rows[ix[0]]["axis"],
                [z[a, a], z[a, 1 - a], z[1 - a, 1 - a], z[1 - a, a], z[a, 2]],
            )
        else:
            g = group(
                [i for i in ix if rows[i]["width"] == 8 or rows[i]["kind"] in TAGS],
                lambda i: rows[i]["kind"],
            )
            main = g["system"]
            if "delete" not in g:
                continue
            assert len(main) == 8 and all(len(g[k]) == 1 for k in TAGS)
            j = next(i for i in main if rows[i]["factor"] == "valid")
            assert all(rows[g[k][0]]["q"] == rows[j]["q"] for k in TAGS)
            changed = [
                (i, k)
                for i, k in zip(main, g["recover"], strict=True)
                if rows[i]["execution"] != rows[k]["execution"]
            ]
            assert len(changed) == 1
            systems[fam] = (dom, g, j, changed[0])
    return base, systems, quad


def evaluate(rows, p, struct):
    base, systems, quad = struct
    y, a = labels(rows)
    t = unpack(p)
    hit = t == y
    coarse = route(p)
    pred = coarse.argmax(1)
    families = {}
    for f, (dom, g, j, (i, r)) in systems.items():
        main = g["system"]

        def rate(factor):
            ids = [i for i in main if rows[i]["factor"] == factor]
            return float(hit[ids].mean())

        views = {k: int(hit[v[0]]) for k, v in g.items() if k in TAGS}
        keep = {k: float(np.mean(t[main] == t[g[k]])) for k in ("sham", "reverse")}
        families[f] = dict(
            domain=dom,
            primary=int(hit[j]) * views["delete"],
            valid=int(hit[j]),
            **views,
            item=float(hit[main].mean()),
            exact=int(all(hit[main])),
            tool=rate("tool"),
            invalid=rate("invalid"),
            missing=rate("missing"),
            ambiguous=rate("ambiguous"),
            transform=rate("transform"),
            mis_skip=float(sum((a[main] == 0) & (pred[main] == 1)) / 3),
            recovered=int(hit[r]),
            recovered_pair=int(hit[i] and hit[r]),
            **keep,
        )
    for f, (dom, axis, ix) in quad.items():
        families[f] = dict(
            domain=dom,
            axis=axis,
            both=int(all(hit[ix[:2]])),
            match=int(hit[ix[0]]),
            mismatch=int(hit[ix[1]]),
            four=int(all(hit[ix[:4]])),
            sham_pair=int(hit[ix[0]] and hit[ix[4]]),
        )
    stats = {}
    for k in ("primary", "both"):
        g = [r for r in families.values() if k in r]
        if g:
            stats.update(
                {m: sum(r[m] for r in g) for m in g[0] if m not in ("axis", "domain")}
            )
    stats["axes"] = {
        k: sum(v["both"] for v in vs)
        for k, vs in group(
            [v for v in families.values() if "axis" in v], lambda x: x["axis"]
        ).items()
    }
    stats["factor"] = {
        k: [int(hit[v].sum()), len(v)]
        for k, v in group(base, lambda i: rows[i]["factor"]).items()
    }
    stats["confusion"] = Counter(E[y[i]] + ">" + E[t[i]] for i in base)
    stats["prob"] = probability(coarse[base], a[base])
    stats["w"] = {}
    for w in (1, 2, 4, 8):
        ids = [
            i for i, r in enumerate(rows) if r["kind"] == "system" and r["width"] == w
        ]
        q = group(ids, lambda i: rows[i]["rid"])
        stats["w"][w] = dict(
            n=len(q),
            exact=sum(int(all(hit[g])) for g in q.values()),
            items=int(sum(hit[ids])),
            route_exact=sum(int(all(a[g] == pred[g])) for g in q.values()),
            wrong=Counter(str(int(sum(~hit[g]))) for g in q.values()),
        )
    return stats, families


def regression(s, rows, p):
    if s == "lang":
        hit = route(p).argmax(1) == labels(rows)[1]
        out = {
            k: int(hit[ix].sum())
            for k, ix in group(range(len(rows)), lambda i: rows[i]["factor"]).items()
        }
        for x, y in [("clean", "mixed"), ("missing", "restored")]:
            vals = [
                {rows[i]["factor"]: hit[i] for i in ix}
                for ix in group(range(len(rows)), lambda i: rows[i]["family"]).values()
            ]
            out[x + "_" + y] = sum(int(g[x] and g[y]) for g in vals)
        return out
    if s == "stress":
        hit = unpack(p) == labels(rows)[0]
        return {
            k: dict(
                n=len(ix),
                items=int(hit[ix].sum()),
                exact=sum(
                    int(all(hit[g]))
                    for g in group(ix, lambda i: rows[i]["rid"]).values()
                ),
            )
            for k, ix in group(range(len(rows)), lambda i: rows[i]["case"]).items()
        }
    return evaluate(rows, p, structure(rows))[0]


def timing(rows, probs):
    doc = read(D / "timing.json")
    ids = group(range(len(rows)), lambda i: rows[i]["rid"])
    out = {}
    for rec in doc["trials"]:
        name = rec["path"]
        key = {"B": BASE, "plus": PRIMARY, "L": "L-8-42"}[name]
        ans = unpack(probs[key])
        gold = labels(rows)[0]
        block = {}
        for w, x in group(rec["hot"], lambda r: r["n"]).items():
            times = sorted(r["ms"] for r in x)
            assert len(times) == 16
            block[w] = dict(
                quantiles=[times[math.ceil(16 * q) - 1] for q in (0.5, 0.95, 0.99)],
                qps=16000 / sum(times),
                unaligned=sum(not r["aligned"] for r in x),
                drift=[
                    r["id"] for r in x if r["actions"] != ans[ids[r["id"]]].tolist()
                ],
                exact=sum(
                    int(r["aligned"] and r["actions"] == gold[ids[r["id"]]].tolist())
                    for r in x
                ),
            )
        out.setdefault(name, []).append(dict(first=rec["warm"][0]["ms"], widths=block))
    return out


def main():
    data = inputs()
    rows = sum((data[s] for s in SOURCES), [])
    raw = {s: responses(s) for s in data}
    probs = {k: np.vstack([raw[s][k] for s in SOURCES]) for k in raw["Coast"]}
    struct = structure(rows)
    stats = {}
    families = {}
    for k, p in probs.items():
        stats[k], families[k] = evaluate(rows, p, struct)
        for part in ("primary", "both"):
            stats[k][part + "_sources"] = {
                s: sum(
                    v[part]
                    for f, v in families[k].items()
                    if part in v and f.startswith(s + "-")
                )
                for s in SOURCES
            }
    write(D / "metrics.json", stats)
    (D / "families.json.gz").write_bytes(pack(families))
    comparisons = {}
    for seed in SEEDS:
        baseline = families[f"B-{seed}"]
        for name in ("plus-8", "QL-8", "L-8", "pick", "oracle"):
            k = name + "-" + str(seed)
            tests = {}
            for m in (
                "primary",
                "valid",
                "delete",
                "item",
                "invalid",
                "mis_skip",
                "tool",
                "ambiguous",
                "recovered_pair",
                "both",
                "mismatch",
                "exact",
            ):
                pairs = [
                    (f.split("-")[0], v["domain"], v[m], families[k][f][m])
                    for f, v in baseline.items()
                    if m in v
                ]
                tests[m] = paired(
                    pairs, m not in ("item", "mis_skip", "ambiguous", "invalid")
                )
                if m == "primary":
                    tests[m]["sources"] = {
                        s: paired(g, True)
                        for s, g in group(pairs, lambda p: p[0]).items()
                    }
            comparisons[k] = tests
    write(D / "pairs.json", comparisons)
    write(
        D / "diagnostics.json",
        {
            s: {k: regression(s, data[s], p) for k, p in raw[s].items()}
            for s in ("dev", "lang", "stress")
        },
    )
    write(D / "latency.json", timing(rows, probs))
    misses = {}
    t = unpack(probs[PRIMARY])
    for i in struct[0]:
        r = rows[i]
        if E[t[i]] != r["execution"]:
            misses.setdefault(
                r["factor"],
                dict(
                    id=r["id"],
                    q=r["q"],
                    h=r["h"],
                    gold=r["execution"],
                    pred=E[t[i]],
                    p=probs[PRIMARY][i].tolist(),
                ),
            )
    write(D / "errors.json", misses)
    print(comparisons[PRIMARY]["primary"])


if __name__ == "__main__":
    main()
