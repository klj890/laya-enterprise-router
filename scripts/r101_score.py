"""R101 paired family outcomes without fitting or selection."""

import math
from collections import Counter
import numpy as np
from r93_fitdata import D, OLD, NEW, STATES, read, write
from r94_panel import FORMS, load, pack, sha
from r91_eval import evaluate
from r81_score import per_family
from r71_score import (
    group,
    labels,
    unpack,
    route,
    pair,
    totals,
    regress,
    fresh,
    probability,
    E,
)


def natural(rows, p):
    t = unpack(p)
    y = labels(rows)[0]
    ok = t == y
    out = {}
    for f, ids in group(range(len(rows)), lambda i: rows[i]["family"]).items():
        g = {(rows[i]["form"], rows[i]["style"], rows[i]["kind"]): i for i in ids}
        assert len(g) == len(ids) == 66
        v = dict(domain=rows[ids[0]]["domain"], source=rows[ids[0]]["source"])
        for m in FORMS:
            ix = np.array([[g[m, q, h] for h in STATES] for q in ("s", "l")])
            a = t[ix]
            hit = ok[ix]
            for k, r in dict(
                static=hit[0].sum(),
                live=hit[1].sum(),
                tool=(a[0] == 2).sum(),
                false_direct=((a[0] == 1) & (y[ix[0]] == 0)).sum(),
                material=hit[0].all(),
                dynamic=hit[1].all(),
                both=hit.all(),
                valid=hit[0, 0],
                mention=hit[0, 1],
                wrong=hit[0, 2],
                expired=hit[0, 3],
                instance=hit[1, 0],
            ).items():
                v[m + "_" + k] = int(r)
            if m == "same":
                base = a
                correct = hit
            elif m != "swap":
                v[m + "_stable"] = int((a == base).sum())
                v[m + "_joint"] = int((hit & correct).sum())
        v["A"] = v["same_valid"] * v["swap_valid"]
        v["B"] = v["same_instance"] * v["swap_instance"]
        v["AB"] = v["A"] * v["B"]
        for h in ("none", "one", "two", "selected"):
            v["ref_" + h] = int(ok[g["ref", "ref", h]])
        v["ref"] = v["ref_none"] * v["ref_one"] * v["ref_two"]
        v["resolve"] = v["ref_two"] * v["ref_selected"]
        v["mixed"] = int(sum(ok[g["mixed", "s", h]] for h in STATES))
        v["revoke"] = int(ok[g["revoke", "s", "valid"]]) * v["same_valid"]
        v["revoke_live"] = int(ok[g["revoke", "l", "valid"]])
        out[f] = v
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
                size == (320 if n == 1 else 16) and len({r["id"] for r in rs}) == size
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
        assert len(raw[part]) == 51
        for k, p in raw[part].items():
            assert (
                p.shape == (len(rs), 4)
                and np.isfinite(p).all()
                and np.allclose(p.sum(1), 1)
            )
            if k in align and part in ("natural", "regression"):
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
    omit = {r[0].split("/")[0] for r in read(D / "review.json")["disputes"]}
    rs = data["natural"]
    ix = [i for i, r in enumerate(rs) if r["form"] == "same"]
    assert len(ix) == 640
    y, a = labels(rs)
    for k, p in raw["natural"].items():
        v = natural(rs, p)
        role = evaluate(data["role"], raw["role"][k])
        t = unpack(p)
        total = totals(v)
        reg, g = regress(data["regression"], raw["regression"][k])
        prior = fresh(data["fresh"], raw["fresh"][k])
        previous = per_family(data["primary"], raw["primary"][k])
        family[k] = dict(natural=v, role=role, old=prior, reg=g, previous=previous)
        total["confusion"] = Counter(E[y[i]] + ">" + E[t[i]] for i in ix)
        total["route"] = probability(route(p)[ix], a[ix])
        total["correct3"] = int((route(p)[ix].argmax(1) == a[ix]).sum())
        for field in ("domain", "source"):
            total[field] = {
                j: totals({f: v[f] for f in names})
                for j, names in group(v, lambda f: v[f][field]).items()
            }
        total["sensitivity"] = (
            totals({f: r for f, r in v.items() if f not in omit})
            if len(omit) < 80
            else {}
        )
        lang = route(raw["lang"][k]).argmax(1) == labels(data["lang"])[1]
        pressure = unpack(raw["pressure"][k]) == labels(data["pressure"])[0]
        metrics[k] = dict(
            natural=total,
            role=totals(role),
            previous=totals(previous),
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
                "natural",
                (
                    "A",
                    "B",
                    "AB",
                    "same_material",
                    "same_static",
                    "same_live",
                    "same_tool",
                    "same_false_direct",
                    "same_valid",
                    "ref",
                    "resolve",
                    "revoke",
                    "swap_live",
                    "mixed",
                    "tail_joint",
                ),
            ),
            ("role", ("A", "B", "ref", "bare_material", "bare_static", "bare_live")),
            ("previous", ("A", "B", "false_tool", "live", "mixed")),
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
        t = unpack(raw["natural"][k])
        for i in ix:
            if y[i] != t[i]:
                errors.setdefault(
                    k + " " + E[y[i]] + ">" + E[t[i]],
                    dict(rs[i], pred=E[t[i]], p=raw["natural"][k][i].tolist()),
                )
    write(D / "errors.json", errors)


if __name__ == "__main__":
    score()
