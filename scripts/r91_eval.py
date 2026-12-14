"""Development-only scoring. All probes are grouped by scenario."""

from collections import Counter
import math
import numpy as np
from r84_role import D, load, OLD, NEW, FORMS, QUESTIONS, STATES, read, write, pack, sha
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
from r81_score import per_family


def evaluate(rs, p):
    t = unpack(p)
    y = labels(rs)[0]
    hit = t == y
    families = {}
    for f, ids in group(range(len(rs)), lambda i: rs[i]["family"]).items():
        g = {(rs[i]["form"], rs[i]["style"], rs[i]["kind"]): i for i in ids}
        assert len(g) == len(ids) == 83
        v = dict(source=rs[ids[0]]["source"], domain=rs[ids[0]]["domain"])
        for form in FORMS:
            ix = np.array([[g[form, u, h] for h in STATES] for u in QUESTIONS])
            a = t[ix]
            b = hit[ix]
            v.update(
                {
                    form + "_" + k: int(value)
                    for k, value in dict(
                        four=b[:, 1].all(),
                        all=b.all(),
                        material=b[1, :].all(),
                        valid=b[1, 0],
                        mention=b[1, 1],
                        wrong=b[1, 2],
                        expired=b[1, 3],
                        static=b[:2].sum(),
                        live=b[2:].sum(),
                        false_tool=(a[:2] == 2).sum(),
                        false_direct=((a == 1) & (y[ix] == 0)).sum(),
                        wrong_skip=(np.isin(a, [1, 2]) & (y[ix] == 0)).sum(),
                        direct=(a[:2, 0] == 1).sum(),
                        l0=b[2].sum(),
                        l1=b[3].sum(),
                        s0=b[0].all(),
                        s0valid=b[0, 0],
                    ).items()
                }
            )
            if form == "bare":
                base = a
                correct = b
            else:
                v[form + "_same"] = int((base == a).sum())
                v[form + "_joint"] = int((correct & b).sum())
        v["A"] = v["bare_four"] * v["header_four"]
        v["B"] = v["bare_valid"] * v["swap_valid"]
        v["B0"] = v["bare_s0valid"] * v["swap_s0valid"]
        for z in ("one", "two", "none"):
            v[z] = int(hit[g["ref", "ref", z]])
        v["ref"] = v["one"] * v["two"] * v["none"]
        families[f] = v
    return families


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
                size == (256 if n == 1 else 16) and len({r["id"] for r in rs}) == size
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
        assert len(raw[part]) == 45
        for k, p in raw[part].items():
            assert (
                p.shape == (len(rs), 4)
                and np.isfinite(p).all()
                and np.allclose(p.sum(1), 1)
            )
            if k in align and part in ("role", "regression"):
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
    omit.update(read(D / "boundaries.json").values())
    rs = data["role"]
    ix = [i for i, r in enumerate(rs) if r["form"] == "bare"]
    assert len(ix) == 1024
    y, a = labels(rs)
    for k, p in raw["role"].items():
        v = evaluate(rs, p)
        t = unpack(p)
        total = totals(v)
        reg, g = regress(data["regression"], raw["regression"][k])
        prior = fresh(data["fresh"], raw["fresh"][k])
        previous = per_family(data["primary"], raw["primary"][k])
        family[k] = dict(role=v, old=prior, reg=g, previous=previous)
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
            if len(omit) < 64
            else {}
        )
        lang = route(raw["lang"][k]).argmax(1) == labels(data["lang"])[1]
        pressure = unpack(raw["pressure"][k]) == labels(data["pressure"])[0]
        metrics[k] = dict(
            role=total,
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
                "role",
                (
                    "A",
                    "B",
                    "B0",
                    "ref",
                    "one",
                    "two",
                    "none",
                    "bare_material",
                    "bare_false_tool",
                    "bare_false_direct",
                    "bare_live",
                    "header_joint",
                    "tail_joint",
                    "han_joint",
                ),
            ),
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
        t = unpack(raw["role"][k])
        for i in ix:
            if y[i] != t[i]:
                errors.setdefault(
                    k + " " + E[y[i]] + ">" + E[t[i]],
                    dict(rs[i], pred=E[t[i]], p=raw["role"][k][i].tolist()),
                )
    write(D / "errors.json", errors)


if __name__ == "__main__":
    score()
