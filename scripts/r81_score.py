"""R81 frozen primary tests and exploratory stress results, no model dependencies."""

from collections import Counter
import math
import numpy as np
from r73_train import D, QUESTIONS, STATES, OLD, NEW, read, write
from r74_panel import load, pack, sha
from r71_score import (
    pair,
    regress,
    fresh,
    totals,
    group,
    labels,
    route,
    unpack,
    probability,
    E,
)


def per_family(rows, p):
    t = unpack(p)
    y = labels(rows)[0]
    hit = t == y
    out = {}
    for name, ids in group(range(len(rows)), lambda i: rows[i]["family"]).items():
        r = rows[ids[0]]
        g = {(rows[i]["style"], rows[i]["kind"]): i for i in ids}
        assert len(g) == len(ids) == 30
        v = dict(source=r["source"], domain=r["domain"])
        for q in (*QUESTIONS, "mixed"):
            ix = [g[q, h] for h in STATES]
            v[q] = int(hit[ix].all())
            v[q + "_hits"] = int(hit[ix].sum())
            v[q + "_tool"] = int((t[ix] == 2).sum())
            for h in (*STATES, "index", "other"):
                v[q + "_" + h] = int(hit[g[q, h]])
        v["A"] = int(all(hit[g[q, "mention"]] for q in QUESTIONS))
        v["B"] = v["s1"]
        v["full"] = int(all(v[q] for q in QUESTIONS))
        v["false_tool"] = v["s0_tool"] + v["s1_tool"]
        v["live"] = v["l0_hits"] + v["l1_hits"]
        v["static"] = v["s0_hits"] + v["s1_hits"]
        v["false_skip"] = int(
            sum(t[g[q, h]] in (1, 2) for q in QUESTIONS[:2] for h in STATES[1:])
        )
        v["both"] = v["B"] * v["s0"]
        v["same_static"] = sum(int(t[g["s0", h]] == t[g["s1", h]]) for h in STATES)
        v["same_live"] = sum(int(t[g["l0", h]] == t[g["l1", h]]) for h in STATES)
        out[name] = v
    return out


def timing(align):
    result = {}
    data = read(D / "timing.json")
    assert data["lock"] == sha(D / "lock.json")
    for trial in data["trials"]:
        path = trial["path"]
        v = dict(first=trial["warm"][0]["ms"], rep=trial["rep"])
        for n, rs in group(trial["hot"], lambda r: r["n"]).items():
            ms = sorted(r["ms"] for r in rs)
            size = len(ms)
            assert (
                size == (192 if n == 1 else 16) and len({r["id"] for r in rs}) == size
            )
            v[n] = dict(
                ms=[ms[math.ceil(size * q) - 1] for q in (0.5, 0.95, 0.99)],
                qps=1000 * size / sum(ms),
                n=size,
                correct=sum(r["actions"] == align[path][r["id"]][1] for r in rs),
                drift=sum(r["actions"] != align[path][r["id"]][0] for r in rs),
                failed=sum(not r["aligned"] for r in rs),
                calls_wrong=sum(r["calls"] != 1 for r in rs),
            )
        result.setdefault(path, []).append(v)
    assert set(result) == {OLD, NEW} and all(len(v) == 4 for v in result.values())
    return result


def score():
    data = load()
    metrics = {}
    family = {}
    raw = {}
    align = {k: {} for k in (OLD, NEW)}
    infer = read(D / "infer.json")
    assert infer["lock"] == sha(D / "lock.json")
    for part, rs in data.items():
        path = D / (part + "-p.npz")
        assert sha(path) == infer["scores"][part]
        with np.load(path, allow_pickle=False) as f:
            raw[part] = dict(f)
        assert len(raw[part]) == 54
        for k, p in raw[part].items():
            assert (
                p.shape == (len(rs), 4)
                and np.isfinite(p).all()
                and np.allclose(p.sum(1), 1)
            )
            if k in align and part in ("primary", "regression"):
                t = unpack(p)
                y = labels(rs)[0]
                align[k].update(
                    {
                        u: (t[ix].tolist(), y[ix].tolist())
                        for u, ix in group(
                            range(len(rs)), lambda i: rs[i]["rid"]
                        ).items()
                    }
                )
    omit = set(read(D / "boundaries.json").values())
    rs = data["primary"]
    ix = [
        i for i, r in enumerate(rs) if r["kind"] in STATES and r["style"] in QUESTIONS
    ]
    assert len(ix) == 768
    y, a = labels(rs)
    assert len(omit) == 4
    for k, p in raw["primary"].items():
        v = per_family(rs, p)
        t = unpack(p)
        total = totals(v)
        reg, g = regress(data["regression"], raw["regression"][k])
        prior = fresh(data["fresh"], raw["fresh"][k])
        family[k] = dict(primary=v, old=prior, reg=g)
        total["confusion"] = Counter(E[y[i]] + ">" + E[t[i]] for i in ix)
        total["route"] = probability(route(p)[ix], a[ix])
        total["correct3"] = int((route(p)[ix].argmax(1) == a[ix]).sum())
        for field in ("domain", "source"):
            total[field] = {
                j: totals({f: v[f] for f in names})
                for j, names in group(v, lambda f: v[f][field]).items()
            }
        total["sensitivity"] = totals({f: r for f, r in v.items() if f not in omit})
        lang = route(raw["lang"][k]).argmax(1) == labels(data["lang"])[1]
        pressure = unpack(raw["pressure"][k]) == labels(data["pressure"])[0]
        metrics[k] = dict(
            primary=total,
            prior=totals(prior),
            reg=reg,
            lang={
                key: int(lang[ids].sum())
                for key, ids in group(
                    range(len(lang)), lambda i: data["lang"][i]["factor"]
                ).items()
            },
            pressure={
                key: sum(
                    int(pressure[j].all())
                    for j in group(ids, lambda i: data["pressure"][i]["rid"]).values()
                )
                for key, ids in group(
                    range(len(pressure)), lambda i: data["pressure"][i]["case"]
                ).items()
            },
        )
    comparisons = {}
    for seed in ("42", "17", "73"):
        old = OLD[:-2] + seed
        new = NEW[:-2] + seed
        comparisons[seed] = {}
        for part, fields in [
            (
                "primary",
                (
                    "A",
                    "B",
                    "s0",
                    "full",
                    "false_tool",
                    "live",
                    "false_skip",
                    "static",
                    "both",
                    "mixed",
                ),
            ),
            ("old", ("q_plain", "two_sided", "revoke_pair")),
            ("reg", ("tool", "recovery", "exact", "item")),
        ]:
            for field in fields:
                control = family[old][part]
                comparison = family[new][part]
                comparisons[seed][part + "_" + field] = pair(
                    [
                        (v["source"], v["domain"], v[field], comparison[f][field])
                        for f, v in control.items()
                    ]
                )
    write(D / "summary.json", metrics)
    write(D / "paired.json", comparisons)
    (D / "families.json.gz").write_bytes(pack(family))
    write(D / "latency.json", timing(align))
    errors = {}
    for k in (OLD, NEW):
        t = unpack(raw["primary"][k])
        for i in ix:
            if y[i] != t[i]:
                errors.setdefault(
                    k + " " + E[y[i]] + ">" + E[t[i]],
                    dict(rs[i], pred=E[t[i]], p=raw["primary"][k][i].tolist()),
                )
    write(D / "errors.json", errors)


if __name__ == "__main__":
    score()
