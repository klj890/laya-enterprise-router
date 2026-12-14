"""Paired action-only scores. No claim about successful tool execution."""

from collections import Counter
from itertools import combinations
from functools import lru_cache
import random
import numpy as np
from r31_coverage import group, read, require, ROOT, LABELS
from plan_accuracy_latency import repair_bound
from enterprise_router.protocol import wilson_interval

THRESH = read(ROOT / "reports/evaluation-protocol-v3.json")["thresholds"]


@lru_cache(maxsize=10)
def draws(size):
    # Match the protocol's random.Random stream and family order.
    rng = random.Random(20260928)
    return np.array(
        [[rng.randrange(size) for _ in range(size)] for _ in range(10000)],
        dtype=np.int32,
    )


def intervals(rows, items):
    by = group(range(len(rows)), lambda i: rows[i]["family"])
    if len(by) < 30:
        return dict(families=len(by), status="insufficient")
    z = np.asarray(
        [np.asarray(items)[v].sum(0) for _, v in sorted(by.items())], dtype=np.float64
    )
    sample = draws(len(by))
    sums = np.concatenate([z[chunk].sum(1) for chunk in np.array_split(sample, 20)])
    result = {}
    for i, name in enumerate(["correct", "delta_to_W"]):
        ratios = sums[:, i] / sums[:, 2]
        require(np.isfinite(ratios).sum() >= 9500, "bootstrap")
        result[name] = np.quantile(ratios, [0.025, 0.975]).tolist()
    return dict(families=len(by), status="ok", **result)


def ratio(a, b):
    return a / b if b else None


def calibration(rows, p):
    p = np.asarray(p, dtype=float)[:, :3]
    require(
        np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-6) and (p >= 0).all(),
        "invalid probability",
    )
    y = np.array([LABELS.index(r["action"]) for r in rows])
    sizes = Counter(r["request"] for r in rows)
    w = np.array([1 / (len(sizes) * sizes[r["request"]]) for r in rows])
    prob = p.max(1)
    hits = p.argmax(1) == y
    bins = np.minimum((prob * 10).astype(int), 9)
    return dict(
        nll=float(-w @ np.log(p[np.arange(len(y)), y].clip(1e-30))),
        brier=float(w @ ((p - np.eye(3)[y]) ** 2).sum(1)),
        ece=float(sum(abs(w[bins == i] @ (prob - hits)[bins == i]) for i in range(10))),
    )


def score(rows, actions, w, p=None, ci=False):
    require(len(rows) == len(actions) == len(w) > 0, "length")
    ids = range(len(rows))
    y = [r["action"] for r in rows]
    hit = [a == b for a, b in zip(y, actions)]
    ref = [a == b for a, b in zip(y, w)]
    g = group(ids, lambda i: rows[i]["request"])
    f = group(ids, lambda i: rows[i]["family"])

    def outcomes(ix, ok):
        return int(all(ok[i] for i in ix))

    pairs = Counter()
    for v in f.values():
        for a, b in combinations(v, 2):
            if (
                rows[a]["source"] == "independent"
                and rows[a]["id"].rsplit(":", 1)[-1] != rows[b]["id"].rsplit(":", 1)[-1]
            ):
                continue
            if rows[a]["q"] != rows[b]["q"] or rows[a]["h"] == rows[b]["h"]:
                continue
            key = "switch" if y[a] != y[b] else "keep"
            pairs[key + "_total"] += 1
            pairs[key + "_both"] += int(hit[a] and hit[b])
            pairs[key + "_changed"] += int(actions[a] != actions[b])
    bins = Counter(map(len, g.values()))
    full = {
        b: sum(outcomes(ix, hit) for ix in g.values() if len(ix) == b) for b in bins
    }
    details = {}
    for b in [*sorted(bins), "overall"]:
        u = [v for v in g.values() if b == "overall" or len(v) == b]
        triples = [
            [outcomes(v, hit), outcomes(v, hit) - outcomes(v, ref), 1] for v in u
        ]
        details[b] = dict(
            n=len(u),
            correct=sum(z[0] for z in triples),
            fixed=sum(z[1] > 0 for z in triples),
            lost=sum(z[1] < 0 for z in triples),
        )
        if ci:
            details[b]["paired"] = intervals([rows[v[0]] for v in u], triples)
    cm = Counter((a, b) for a, b in zip(y, actions))
    totals = Counter(y)
    r, s, c = LABELS
    rates = dict(
        retrieve_recall=ratio(cm[r, r], totals[r]),
        skip_correct=ratio(cm[s, s], totals[s]),
        clarify_recall=ratio(cm[c, c], totals[c]),
        skip_rag_misfire=ratio(cm[s, r], totals[s]),
        clarify_rag_misfire=ratio(cm[c, r], totals[c]),
        skip_wrong_clarify=ratio(cm[s, c], totals[s]),
        nonrag_rag_misfire=ratio(cm[s, r] + cm[c, r], totals[s] + totals[c]),
        skip_precision=ratio(cm[s, s], actions.count(s)),
    )
    fails = []
    for name, val in rates.items():
        if name not in THRESH or val is None:
            continue
        if not THRESH[name].get("minimum", 0) <= val <= THRESH[name].get("maximum", 1):
            fails.append(name)

    def subset(fn):
        indices = [i for i in ids if fn(rows[i])]
        return [sum(hit[i] for i in indices), len(indices)]

    ans = dict(
        correct=sum(hit),
        total=len(hit),
        new_correct=sum(i and not j for i, j in zip(hit, ref)),
        new_wrong=sum(j and not i for i, j in zip(hit, ref)),
        families=len(f),
        all_correct_families=sum(outcomes(v, hit) for v in f.values()),
        confusion={a: {b: cm[a, b] for b in (*LABELS, "unsupported")} for a in LABELS},
        rates=rates,
        below_target=fails,
        requests=details,
        pairs=pairs,
        unfinished=sum(a not in LABELS for a in actions),
        fixed=subset(lambda x: x.get("focus") is False),
        focus=subset(lambda x: x.get("focus") is True),
        execution={
            k: subset(lambda x: x["execution"] == k) for k in ("direct", "live_tool")
        },
        strata={
            k: subset(lambda x: x.get("stratum", x["domain"]) == k)
            for k in sorted({x.get("stratum", x["domain"]) for x in rows})
        },
        errors={
            a + ">" + b: next(
                (rows[i]["id"] for i in ids if y[i] == a and actions[i] == b), None
            )
            for a in LABELS
            for b in LABELS
            if a != b
        },
    )
    if set(bins) == {2, 4, 8}:
        ans["bound"] = repair_bound(bins, full, THRESH)
    if set(bins) == {1}:
        ans["wilson"] = wilson_interval(sum(hit), len(hit))
    if p is not None:
        ans["calibration"] = calibration(rows, p)
    if all(r["source"] == "language" for r in rows):
        ans["recovery"] = {}
        for label in LABELS[:2]:
            both = [
                [i for i in v if rows[i]["domain"] in ("missing", "restored")]
                for v in f.values()
                if any(y[i] == label for i in v)
            ]
            ans["recovery"][label] = [sum(outcomes(v, hit) for v in both), len(both)]
        ans["need_clarify"] = subset(lambda x: x["action"] == "clarify")
        ans["overclarify"] = [
            sum(a == c and t != c for a, t in zip(actions, y)),
            len(rows) - totals[c],
        ]
    if rows[0]["source"] == "independent":
        ans["focus_fixed"] = Counter(
            "".join(
                str(outcomes([i for i in v if rows[i]["focus"] == focus], hit))
                for focus in (True, False)
            )
            for v in g.values()
        )
    return ans
