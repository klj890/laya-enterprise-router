"""No fitting. Score primary, robustness, regressions and timing."""

import math
from collections import Counter
import numpy as np
from r64_panel import (
    D,
    EV,
    STATES,
    SOURCES,
    NEW,
    OLD,
    read,
    write,
    group,
    sha,
    load,
    pack,
)
from r52_evaluate import E, labels, probability, SEEDS
from r52_audit import unpack, route


def probs(tag):
    p = D / (tag + "-p.npz")
    assert sha(p) == read(D / "infer.json")["scores"][tag]
    with np.load(p, allow_pickle=False) as bank:
        return dict(bank)


def pair(obs):
    x = np.asarray([v[2:] for v in obs], dtype=float)
    d = x[:, 1] - x[:, 0]
    n = len(d)
    draws = np.zeros(10000)
    rng = np.random.default_rng(7201)
    for _, ix in sorted(group(range(n), lambda i: obs[i][:2]).items()):
        draws += d[rng.choice(ix, (10000, len(ix)))].sum(1)
    won = int(sum(d > 0))
    lost = int(sum(d < 0))
    out = dict(
        n=n,
        control=float(x[:, 0].mean()),
        candidate=float(x[:, 1].mean()),
        won=won,
        lost=lost,
        delta=float(d.mean()),
        ci=np.quantile(draws / n, [0.025, 0.975]).tolist(),
    )
    if np.isin(x, [0, 1]).all():
        out["p"] = min(
            1,
            2
            * sum(math.comb(won + lost, i) for i in range(min(won, lost) + 1))
            / 2 ** (won + lost),
        )
    return out


def fresh(rows, p):
    t = unpack(p)
    hit = t == labels(rows)[0]
    families = {}
    for f, ids in group(range(len(rows)), lambda i: rows[i]["family"]).items():
        r = rows[ids[0]]
        g = {(rows[i]["style"], rows[i]["index"], rows[i]["kind"]): i for i in ids}
        assert len(g) == len(ids) == 30
        v = dict(domain=r["domain"], source=r["source"])
        for style in ("q", "paraphrase"):
            for tag in ("plain", "neutral", "echo"):
                ii = [g[style, tag, s] for s in STATES]
                k = style + "_" + tag
                v[k] = int(all(hit[ii]))
                v[k + "_valid"] = int(hit[ii[0]])
                v[k + "_skip"] = int(sum(t[i] in (1, 2) for i in ii[1:]))
                if k == "q_plain":
                    v.update({s: int(hit[i]) for i, s in zip(ii, STATES)})
                    v["misskip"] = v[k + "_skip"] / 3
                    v["acc"] = float(hit[ii].mean())
        v["both_forms"] = v["q_plain"] * v["paraphrase_plain"]
        for k in ("both", "reversed", "left", "right", "before", "after"):
            v[k] = int(hit[g["q", "stress", k]])
        v["two_sided"] = v["both"] * v["reversed"] * v["left"] * v["right"]
        v["revoke_pair"] = v["before"] * v["after"] * v["valid"]
        families[f] = v
    return families


def regress(rows, p):
    t = unpack(p)
    y, a = labels(rows)
    hit = t == y
    ids = group(range(len(rows)), lambda i: rows[i]["family"])
    fam = {}
    base = []
    for f, ix in ids.items():
        g = group(
            ix,
            lambda i: rows[i]["kind"]
            if rows[i]["kind"] != "system"
            else str(rows[i]["width"]),
        )
        main = g["8"]
        base.extend(main)
        assert len(main) == 8
        changed = [
            (i, j) for i, j in zip(main, g["recover"], strict=True) if y[i] != y[j]
        ]
        assert len(changed) == 1
        i, j = changed[0]
        s = next(x for x in main if rows[x]["factor"] == "valid")
        z = next(x for x in main if rows[x]["factor"] == "tool")
        fam[f] = dict(
            domain=rows[i]["domain"],
            source=f.split("-")[0],
            tool=int(hit[z]),
            recovery=int(hit[i] and hit[j]),
            recover=int(hit[j]),
            valid=int(hit[s]),
            exact=int(all(hit[main])),
            item=float(hit[main].mean()),
            misskip=float(sum((a[main] == 0) & np.isin(t[main], [1, 2])) / 3),
            index_pair=int(hit[g["near"][0]] and hit[g["delete_echo"][0]]),
            index_wrong=int(t[g["delete_echo"][0]] in (1, 2)),
            delete_pair=int(hit[s] and hit[g["delete"][0]]),
            sham=float(np.mean(t[main] == t[g["sham"]])),
            reverse=float(np.mean(t[main] == t[g["reverse"]])),
        )
    out = totals(fam)
    out["confusion"] = Counter(E[y[i]] + ">" + E[t[i]] for i in base)
    out["factor"] = {
        k: int(hit[v].sum())
        for k, v in group(base, lambda i: rows[i]["factor"]).items()
    }
    out["prob"] = probability(route(p)[base], a[base])
    out["buckets"] = {}
    for w in (2, 4, 8):
        rid = group(
            [
                i
                for i, r in enumerate(rows)
                if r["kind"] == "system" and r["width"] == w
            ],
            lambda i: rows[i]["rid"],
        )
        out["buckets"][w] = [
            len(rid),
            sum(int(all(hit[g])) for g in rid.values()),
            sum(int(hit[g].sum()) for g in rid.values()),
        ]
    return out, fam


def totals(fs):
    return {
        k: sum(x[k] for x in fs.values())
        for k in next(iter(fs.values()))
        if k not in ("source", "domain")
    }


def clock(summary):
    traces = read(D / "timing.json")
    assert traces["lock"] == sha(D / "lock.json")
    trial = {}
    for doc in traces["trials"]:
        k = doc["path"]
        tabs = {}
        for w, rows in group(doc["hot"], lambda r: r["n"]).items():
            ms = sorted(r["ms"] for r in rows)
            n = len(ms)
            assert n == (96 if w == 1 else 16)
            tabs[w] = dict(
                n=n,
                ms=[ms[math.ceil(n * q) - 1] for q in (0.5, 0.95, 0.99)],
                qps=n * 1000 / sum(ms),
                drift=[r["id"] for r in rows if r["actions"] != summary[k][r["id"]][0]],
                correct=sum(
                    int(r["aligned"] and r["actions"] == summary[k][r["id"]][1])
                    for r in rows
                ),
                failed=sum(not r["aligned"] for r in rows),
                extra=sum(r["calls"] > 1 for r in rows),
            )
        trial.setdefault(k, []).append(dict(first=doc["warm"][0]["ms"], widths=tabs))
    return trial


def main():
    data = load()
    raw = {k: probs(k) for k in data}
    metrics = {}
    fam = {}
    cf = {}
    disputes = {r["family"] for r in read(D / "review.json")["disputes"]}
    for key, p in raw["fresh"].items():
        f = fresh(data["fresh"], p)
        a = totals(f)
        a["sources"] = {
            s: totals({k: v for k, v in f.items() if v["source"] == s}) for s in SOURCES
        }
        a["uncontested"] = [
            len(f) - len(disputes),
            sum(r["q_plain"] for k, r in f.items() if k not in disputes),
        ]
        b, g = regress(data["regression"], raw["regression"][key])
        fam[key] = dict(fresh=f, regression=g)
        lang = route(raw["lang"][key]).argmax(1) == labels(data["lang"])[1]
        a["lang"] = {
            k: int(lang[v].sum())
            for k, v in group(
                range(len(lang)), lambda i: data["lang"][i]["factor"]
            ).items()
        }
        hit = unpack(raw["pressure"][key]) == labels(data["pressure"])[0]
        a["pressure"] = {
            k: sum(
                int(all(hit[q]))
                for q in group(v, lambda i: data["pressure"][i]["rid"]).values()
            )
            for k, v in group(
                range(len(hit)), lambda i: data["pressure"][i]["case"]
            ).items()
        }
        metrics[key] = dict(fresh=a, regression=b)
    for seed in SEEDS:
        old = fam[f"old-{seed}"]
        for prefix in [
            "new-111-0-8",
            "raw-111-0-8",
            "null-111-0-8",
            "rich-111-0-8",
            "filter",
        ]:
            key = f"{prefix}-{seed}"
            tests = {}
            for part, names in (
                (
                    "fresh",
                    (
                        "q_plain",
                        "valid",
                        "mention",
                        "wrong",
                        "expired",
                        "misskip",
                        "q_echo",
                        "paraphrase_plain",
                        "two_sided",
                        "revoke_pair",
                    ),
                ),
                (
                    "regression",
                    ("item", "exact", "recovery", "tool", "misskip", "index_wrong"),
                ),
            ):
                for m in names:
                    pairs = [
                        (v["source"], v["domain"], v[m], fam[key][part][k][m])
                        for k, v in old[part].items()
                    ]
                    tests[part + "_" + m] = pair(pairs)
            cf[key] = tests
    write(D / "summary.json", metrics)
    write(D / "paired.json", cf)
    (D / "families.json.gz").write_bytes(pack(fam))
    align = {}
    for k in (OLD, NEW):
        align[k] = {}
        for part in ("fresh", "regression"):
            rows = data[part]
            t = unpack(raw[part][k])
            y = labels(rows)[0]
            align[k].update(
                {
                    uid: (t[g].tolist(), y[g].tolist())
                    for uid, g in group(
                        range(len(rows)), lambda i: rows[i]["rid"]
                    ).items()
                }
            )
    write(D / "latency.json", clock(align))
    errors = {}
    for i, r in enumerate(data["fresh"]):
        if r["style"] != "q" or r["index"] != "plain":
            continue
        v = align[NEW][r["rid"]]
        if v[0] != v[1]:
            errors.setdefault(
                r["kind"],
                dict(
                    id=r["id"],
                    q=r["q"],
                    h=r["h"],
                    gold=r["execution"],
                    pred=E[v[0][0]],
                    p=raw["fresh"][NEW][i].tolist(),
                ),
            )
    write(D / "errors.json", errors)
    # The old model on the previous panel must still match archived counts.
    prev = read(EV / "r62/metrics.json")["plus-8-42"]
    print(
        cf[NEW]["fresh_q_plain"],
        metrics[OLD]["regression"]["buckets"][8],
        prev["w"]["8"]["items"],
    )


if __name__ == "__main__":
    main()
