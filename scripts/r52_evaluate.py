"""Independent CPU scoring of sealed predictions, no model selection."""

import json
import math
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports/evidence/r52"
W = ROOT / "checkpoints/r47/work"
C = D / "cloud"
E = ("retrieve", "direct", "live_tool", "clarify")
R = ("retrieve", "skip", "clarify")
SEEDS = [42, 17, 73]
FIND = "chain-8-42"


def read(p):
    return json.loads(p.read_text())


def write(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def group(xs, key):
    r = defaultdict(list)
    for x in xs:
        r[key(x)].append(x)
    return r


def predict(p, c):
    assert p.shape[1] == 4 and np.isfinite(p).all() and np.max(abs(p.sum(1) - 1)) < 1e-5
    route = np.array([p[:, 0], p[:, 1] + p[:, 2], p[:, 3]]).T
    a = route.argmax(1)
    e = np.where(a == 0, 0, np.where(a == 2, 3, np.where(p[:, 1] >= p[:, 2], 1, 2)))
    z = np.maximum(route.astype(float), 1e-30) ** (1 / c["T"])
    z /= z.sum(1, keepdims=True)
    sets = 1 - z <= c["q"]
    return dict(e=e, a=a, p=route, z=z, sets=sets)


def labels(rows):
    e = np.array([E.index(t["execution"]) for t in rows])
    return e, np.array([0, 1, 1, 2])[e]


def probability(p, y):
    n = len(p)
    h = p.argmax(1) == y
    c = p.max(1)
    buckets = np.minimum(9, (c * 10).astype(int))
    bins = []
    for i in range(10):
        g = buckets == i
        bins.append(
            [
                int(g.sum()),
                float(c[g].mean()) if g.any() else None,
                float(h[g].mean()) if g.any() else None,
            ]
        )
    return dict(
        nll=float(-np.log(np.maximum(p[np.arange(n), y], 1e-30)).mean()),
        brier=float(((p - np.eye(3)[y]) ** 2).sum(1).mean()),
        ece=float(sum(m * abs(u - v) for m, u, v in bins if m) / n),
        bins=bins,
    )


def metrics(rows, t, ix):
    assert len(ix)
    sub = [rows[i] for i in ix]
    e, a = labels(sub)
    aa = t["a"][ix]
    ee = t["e"][ix]
    sets = t["sets"][ix]
    auto = sets.sum(1) == 1
    hit = ee == e
    cover = sets[np.arange(len(e)), a]
    req = group(range(len(e)), lambda i: sub[i]["rid"])
    family = group(range(len(e)), lambda i: sub[i]["family"])
    return dict(
        n=len(ix),
        requests=len(req),
        correct=int(hit.sum()),
        routes=int(sum(aa == a)),
        exact=sum(int(all(hit[g])) for g in req.values()),
        route_exact=sum(int(all(aa[g] == a[g])) for g in req.values()),
        wrong=Counter(str(int((~hit[g]).sum())) for g in req.values()),
        executions=Counter(E[i] + ">" + E[j] for i, j in zip(e, ee)),
        route=Counter(R[i] + ">" + R[j] for i, j in zip(a, aa)),
        auto=int(auto.sum()),
        auto_wrong=int(sum(auto & (aa != a))),
        auto_misskip=int(sum(auto & (aa == 1) & (a == 0))),
        covered=int(cover.sum()),
        families=len(family),
        families_covered=sum(int(all(cover[g])) for g in family.values()),
        sizes=Counter(map(str, sets.sum(1))),
        review_requests=sum(int(not all(auto[g])) for g in req.values()),
        raw=probability(t["p"][ix], a),
        cal=probability(t["z"][ix], a),
    )


def quad(rows, t):
    result = {}
    for f, g in group(
        [i for i, r in enumerate(rows) if r["kind"] == "quad"],
        lambda i: rows[i]["family"],
    ).items():
        ids = {(rows[i]["row"], rows[i]["col"]): i for i in g}
        assert len(ids) == 6
        x = next(rows[i]["row"] for i in g if rows[i]["primary"])

        def ok(a, b):
            return int(t["e"][ids[a, b]] == (1 if a == b or b == 2 else 0))

        result[f] = dict(
            domain=rows[g[0]]["domain"],
            axis=rows[g[0]]["axis"],
            direct=ok(x, x),
            retrieve=ok(x, 1 - x),
            both=ok(x, x) * ok(x, 1 - x),
            four=int(all(ok(a, b) for a in (0, 1) for b in (0, 1))),
            sham=ok(x, x) * ok(x, 2),
        )
    return result


def systems(rows, t):
    out = {}
    for f, g in group(
        [i for i, r in enumerate(rows) if r["width"] == 8], lambda i: rows[i]["family"]
    ).items():
        ix = group(g, lambda i: rows[i]["kind"])
        main = ix["system"]
        assert len(main) == 8

        def gold(i):
            return E.index(rows[i]["execution"])

        def good(i):
            return t["e"][i] == gold(i)

        ch = [
            (i, j)
            for i, j in zip(main, ix["recover"], strict=True)
            if gold(i) != gold(j)
        ]
        assert len(ch) == 1
        i, j = ch[0]
        rec = dict(
            domain=rows[i]["domain"],
            exact=int(all(map(good, main))),
            item=float(np.mean(list(map(good, main)))),
            recover=int(good(j)),
            recover_pair=int(good(i) and good(j)),
            tool=int(all(good(a) for a in main if gold(a) == 2)),
            mis_skip=sum(int(gold(a) == 0 and t["a"][a] == 1) for a in main) / 3,
            unclear=float(np.mean([good(a) for a in main if gold(a) == 3])),
        )
        for v in ("sham", "reverse", "recover"):
            pairs = [
                (a, b) for a, b in zip(main, ix[v], strict=True) if gold(a) == gold(b)
            ]
            rec[v + "_keep"] = float(
                np.mean([t["e"][a] == t["e"][b] for a, b in pairs])
            )
        out[f] = rec
    return out


def mix(rows, b, v):
    idx = np.zeros(len(rows), dtype=bool)
    for g in group(range(len(rows)), lambda i: rows[i]["rid"]).values():
        if np.any(b["sets"][g].sum(1) != 1):
            idx[g] = True
    return {
        k: np.where(idx[:, None] if b[k].ndim == 2 else idx, v[k], b[k]) for k in b
    }, idx


def paired(fast, slow, metric, exact=False):
    assert set(fast) == set(slow)
    obs = [
        (k.split("-")[0], r["domain"], r.get("axis", ""), r[metric], slow[k][metric])
        for k, r in fast.items()
    ]

    def summary(pool):
        n = len(pool)
        d = np.array([c - b for s, g, a, b, c in pool])
        w, lost = int(sum(d > 0)), int(sum(d < 0))
        rng = np.random.default_rng(20260928)
        draws = np.zeros(10000)
        for _, ii in sorted(group(range(n), lambda i: pool[i][:2]).items()):
            draws += d[rng.choice(ii, size=(10000, len(ii)), replace=True)].sum(1)
        return dict(
            n=n,
            B=sum(t[3] for t in pool),
            V=sum(t[4] for t in pool),
            wins=w,
            losses=lost,
            delta=float(d.mean()),
            ci=np.quantile(draws / n, [0.025, 0.975]).tolist() if n >= 30 else None,
            p=min(
                1.0,
                2
                * sum(math.comb(w + lost, i) for i in range(min(w, lost) + 1))
                / 2 ** (w + lost),
            )
            if exact
            else None,
        )

    r = summary(obs)
    r["sources"] = {s: summary(g) for s, g in group(obs, lambda t: t[0]).items()}
    if exact:
        r["axes"] = {s: summary(g) for s, g in group(obs, lambda t: t[2]).items()}
        r["domains"] = {s: summary(g) for s, g in group(obs, lambda t: t[1]).items()}
    return r


def verify():
    for p, h in read(ROOT / "reports/evidence/r48/lock.json").items():
        assert sha(ROOT / p) == h, p
    doc = read(D / "lock.json")
    for p, h in doc["sources"].items():
        assert sha(ROOT / p) == h, p
    for p, h in doc["inputs"].items():
        assert sha(W / p) == h, p
    assert sha(W / "r49_heads.py") == sha(ROOT / "scripts/r49_heads.py")
    assert sha(W / "r48_reader.py") == sha(ROOT / "scripts/r48_reader.py")


def get(source, k, arm):
    config = read(source / (arm + "-fit.json"))
    assert config["code"] == sha(W / "r49_heads.py")
    assert config["data"] == sha(W / "train.json")
    meta = read(source / f"{arm}-{'train' if k in ('dev', 'lang') else 'confirm'}.json")
    assert meta["code"] == sha(W / "r48_reader.py")
    assert meta["data"] == sha(
        W / ("train.json" if k in ("dev", "lang") else "confirm.json")
    )
    with np.load(source / f"{arm}-{k}-p.npz", allow_pickle=False) as f:
        assert len(f.files) == len(config["models"]) == 16
        return {
            name: predict(f[name], m["cal"]) for name, m in config["models"].items()
        }


def joint(allp):
    return {
        key: {k: np.concatenate([t[key][k] for t in allp]) for k in allp[0][key]}
        for key in allp[0]
    }


def analyze(rows, preds):
    ret = {}
    fam = {}
    switches = {}
    for z in SEEDS:
        k = "chain-8-" + str(z)
        preds["BV-" + k], mask = mix(rows, preds["B-" + k], preds["V-" + k])
        info = {}
        for w in (1, 2, 4, 8):
            ids = [
                i
                for i, r in enumerate(rows)
                if r["kind"] == "system" and r["width"] == w
            ]
            n = len(ids) // w
            a = preds["B-" + k]["e"][ids]
            v = preds["V-" + k]["e"][ids]
            truth = labels([rows[i] for i in ids])[0]
            b = (a == truth).reshape(-1, w).all(1)
            c = (v == truth).reshape(-1, w).all(1)
            sent = mask[ids].reshape(-1, w)[:, 0]
            info[w] = dict(
                n=n,
                sent=int(sent.sum()),
                fixed=int((~b & c & sent).sum()),
                damaged=int((b & ~c & sent).sum()),
                ideal=min(n, int(b.sum()) + n // 10),
                oracle_union=int((b | c).sum()),
            )
        switches[z] = info
    ix = group(
        range(len(rows)),
        lambda i: "w" + str(rows[i]["width"])
        if rows[i]["kind"] == "system"
        else rows[i]["kind"],
    )
    ix["primary"] = [
        i for i in ix["quad"] if rows[i]["col"] != 2 and rows[i]["primary"]
    ]
    for name, t in preds.items():
        q = quad(rows, t)
        s = systems(rows, t)
        fam[name] = dict(quad=q, system=s)
        out = {k: metrics(rows, t, v) for k, v in ix.items()}
        hits = t["e"] == labels(rows)[0]
        out["factor"] = {
            k: [int(hits[g].sum()), len(g)]
            for k, g in group(ix["w8"], lambda i: rows[i]["factor"]).items()
        }
        out["summary"] = {
            k: sum(r[k] for r in q.values())
            for k in ("both", "direct", "retrieve", "four", "sham")
        }
        out["system_means"] = {
            k: float(np.mean([r[k] for r in s.values()]))
            for k in next(iter(s.values()))
            if k != "domain"
        }
        ret[name] = out
    return ret, fam, switches


def language(rows, preds):
    out = {}
    g = group(range(len(rows)), lambda i: rows[i]["family"])
    for name, t in preds.items():
        hits = t["a"] == labels(rows)[1]
        table = {
            k: int(hits[ix].sum())
            for k, ix in group(range(len(rows)), lambda i: rows[i]["factor"]).items()
        }
        pairs = {}
        for x, y in [
            ("clean", "mixed"),
            ("clean", "typo"),
            ("missing", "restored"),
            ("mixed", "mixed_missing"),
        ]:
            a = [{rows[i]["factor"]: i for i in v} for v in g.values()]
            pairs[x + "-" + y] = dict(
                both=sum(int(hits[p[x]] and hits[p[y]]) for p in a),
                changes=sum(int(t["a"][p[x]] != t["a"][p[y]]) for p in a),
            )
        out[name] = dict(hits=table, pairs=pairs)
    return out


def durations(rows, preds):
    samples = {}
    byid = group(range(len(rows)), lambda i: rows[i]["rid"])
    for k in ["B", "V", "BV"]:
        results = []
        for rep in range(3):
            doc = read(C / f"timing-{k}-{rep}.json")
            assert doc["code"] == sha(W / "r52_latency.py")
            assert len(doc["warm"]) == 5 and len(doc["hot"]) == 64
            uids = [r["id"] for r in doc["hot"]]
            assert len(set(uids)) == 64 and uids == samples.setdefault(rep, uids)
            details = {}
            for n, g in group(doc["hot"], lambda r: r["n"]).items():
                assert len(g) == 16
                elapsed = sorted(r["ms"] for r in g)
                mismatches = []
                unaligned = []
                correct = 0
                for r in g:
                    ix = byid[r["id"]]
                    if not r["aligned"] or len(r["actions"]) != n:
                        unaligned.append(r["id"])
                    elif r["actions"] == [E.index(rows[i]["execution"]) for i in ix]:
                        correct += 1
                    if r["actions"] != preds[k + "-" + FIND]["e"][ix].tolist():
                        mismatches.append(r["id"])
                details[n] = dict(
                    ms=[
                        elapsed[math.ceil(q * len(g)) - 1] for q in (0.5, 0.95, 0.99, 1)
                    ],
                    qps=1000 * len(g) / sum(elapsed),
                    mismatch=mismatches,
                    incomplete=unaligned,
                    correct=correct,
                    escalated=sum(r["escalated"] for r in g),
                    counts={
                        a: [
                            sum(b[i] for r in g for b in r["sizes"][a])
                            for i in range(3)
                        ]
                        for a in "BV"
                    },
                )
            results.append(
                dict(
                    first=doc["warm"][0]["ms"],
                    load=doc["load"],
                    peak=doc["peak"],
                    rss=doc["rss_kib"],
                    widths=details,
                )
            )
        samples[k] = dict(
            runs=results,
            worst={
                n: max(r["widths"][n]["ms"][1] for r in results) for n in (1, 2, 4, 8)
            },
        )
    return {k: samples[k] for k in ("B", "V", "BV")}


def complementarity(rows, full):
    """Post hoc ceilings only. No routing rule is learned here."""
    idx = {}
    for w in (1, 8):
        ids = [
            i for i, r in enumerate(rows) if r["kind"] == "system" and r["width"] == w
        ]
        idx[w] = {(rows[i]["family"], rows[i]["q"]): i for i in ids}
        assert len(idx[w]) == len(ids) == 512
    assert idx[1].keys() == idx[8].keys()
    eight = list(idx[8].values())
    one = [idx[1][key] for key in idx[8]]
    gold = labels(rows)[0]
    assert np.array_equal(gold[one], gold[eight])
    families = group(range(512), lambda i: rows[eight[i]]["family"])
    assert len(families) == 64 and all(len(g) == 8 for g in families.values())
    fields = group(range(512), lambda i: rows[eight[i]]["factor"])
    keys = ["B-" + FIND, "V-" + FIND, "B-ttt-8-0", "V-ttt-8-0"]
    hit = {k: full[k]["e"][eight] == gold[eight] for k in keys}
    out = {}
    for n in (2, 4):
        ok = np.logical_or.reduce([hit[k] for k in keys[:n]])
        out[str(n)] = dict(
            heads=keys[:n],
            items=int(ok.sum()),
            exact=sum(int(all(ok[g])) for g in families.values()),
            missed={f: int(sum(~ok[g])) for f, g in fields.items()},
        )
    shifts = {}
    for k in keys:
        before = full[k]["e"][one] == gold[one]
        after = hit[k]
        shifts[k] = {
            f: dict(
                single=int(before[g].sum()),
                eight=int(after[g].sum()),
                gained=int(sum(~before[g] & after[g])),
                lost=int(sum(before[g] & ~after[g])),
            )
            for f, g in fields.items()
        }
    return dict(oracle=out, width_change=shifts)


def main():
    verify()
    train = read(W / "train.json")
    data = read(W / "confirm.json")
    results = {}
    fam = {}
    drift = {}
    for k, rows in [("dev", train["dev"]), ("lang", train["lang"]), *data.items()]:
        predictions = {**get(C, k, "B"), **get(C, k, "V")}
        local = get(ROOT / "reports/evidence/r48/mps", k, "B")
        drift[k] = {
            key: dict(
                actions=int((t["e"] != predictions[key]["e"]).sum()),
                max_p=float(abs(t["p"] - predictions[key]["p"]).max()),
            )
            for key, t in local.items()
        }
        if k == "lang":
            write(D / "language.json", language(rows, predictions))
            continue
        results[k] = predictions
    rows = data["North"] + data["South"]
    full = joint([results["North"], results["South"]])
    write(D / "posthoc.json", complementarity(rows, full))
    for k, rr in [("dev", train["dev"]), *data.items(), ("both", rows)]:
        out, fs, sw = analyze(rr, results[k] if k != "both" else full)
        write(D / (k + "-metrics.json"), dict(metrics=out, switch=sw))
        if k == "both":
            fam = fs
    write(D / "families.json", fam)
    write(D / "drift.json", drift)
    stats = {}
    for z in SEEDS:
        for arm in ("V", "BV"):
            k = "-chain-8-" + str(z)
            b = fam["B" + k]
            v = fam[arm + k]
            stats[arm + str(z)] = {
                m: paired(b[g], v[g], m, m == "both")
                for g, fields in [
                    ("quad", ["both", "direct", "retrieve", "four", "sham"]),
                    (
                        "system",
                        [
                            "exact",
                            "item",
                            "tool",
                            "mis_skip",
                            "unclear",
                            "recover",
                            "recover_pair",
                        ],
                    ),
                ]
                for m in fields
            }
    write(D / "paired.json", stats)
    write(D / "latency.json", durations(rows, full))
    cases = {}
    for k in ("B", "V", "BV"):
        t = full[k + "-" + FIND]
        for i, r in enumerate(rows):
            if (
                r["kind"] == "system"
                and r["width"] == 8
                and E[t["e"][i]] != r["execution"]
            ):
                cases.setdefault(
                    k + " " + r["factor"],
                    dict(
                        id=r["id"],
                        q=r["q"],
                        h=r["h"],
                        gold=r["execution"],
                        pred=E[t["e"][i]],
                        raw=t["p"][i].tolist(),
                        cal=t["z"][i].tolist(),
                        selected=t["sets"][i].tolist(),
                    ),
                )
    write(D / "errors.json", cases)
    for k, r in stats.items():
        m = r["both"]
        print(k, m["B"], m["V"], m["ci"], m["p"], r["exact"]["B"], r["exact"]["V"])


if __name__ == "__main__":
    main()
