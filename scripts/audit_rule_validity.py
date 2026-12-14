"""Independent recount from probabilities. Reads no held-out partitions."""

from collections import Counter
import sys
import math
import numpy as np
from r41_cases import (
    EV,
    DIR,
    read,
    save,
    require,
    requests,
    flatten,
    sha,
    digest,
    group,
)
from r46_lock import verify, R
from evidence_study import choose
from r44_selector import accuracy

R3 = ("retrieve", "skip", "clarify")


def decode(p):
    require(np.isfinite(p).all() and np.max(abs(p.sum(1) - 1)) < 1e-5, "mass")
    if p.shape[1] == 3:
        return [R3[i] for i in p.argmax(1)]
    a, b, c, d = p.astype("float64").T
    z = np.stack((a, b + c, d), 1).argmax(1)
    return [
        "retrieve"
        if v == 0
        else "clarify"
        if v == 2
        else "direct"
        if b[i] >= c[i]
        else "live_tool"
        for i, v in enumerate(z)
    ]


def validate(s):
    root = EV / "r44" if s == "dev" else R
    req = requests(s)
    rows = flatten(req)
    qm = read(root / (s + "-metrics.json"))
    check = read(DIR[s] / (s + "-vectors.json"))["projection"]
    require(
        not check["mismatch"] and check["projected"]["conflicts"] == 0,
        "projection error",
    )
    require(
        qm["rows"] == digest(rows) and qm["raw_sha"] == sha(root / (s + "-prob.npz")),
        "drift",
    )
    ptr = {r["id"]: i for i, r in enumerate(rows)}
    reps = group(
        [
            ptr[r["id"] + "#0"]
            for r in req
            if r["kind"] == "quad" and r["col"] != 2 and r["primary"]
        ],
        lambda i: rows[i]["family"],
    )
    bywidth = {
        w: [i for i, r in enumerate(rows) if r["kind"] == "system" and r["width"] == w]
        for w in (1, 2, 4, 8)
    }
    sel = read(DIR[s] / (s + "-selector.json"))["selected"]["S"]
    ix = bywidth[8]
    system = [rows[i] for i in ix]
    loc = []
    split = []
    for r in system:
        part = choose(r["q"], r["h"])
        if part and part not in r["frags"]:
            split.append(r["id"])
        loc.append([r["frags"].index(part)] if part in r["frags"] else [])
    corrected = accuracy(system, loc)
    supplemental = {}
    examples = {}
    with np.load(root / (s + "-prob.npz"), allow_pickle=False) as store:
        for name in store.files:
            prob = store[name]
            acts = decode(prob)
            old = prob.shape[1] == 3
            hit = np.array(
                [
                    a == r["action" if old else "execution"]
                    for a, r in zip(acts, rows, strict=True)
                ]
            )
            out = qm["metrics"][name]
            require(
                sum(all(hit[g]) for g in reps.values()) == out["quad"]["both"],
                "primary",
            )
            for w, indices in bywidth.items():
                failures = (~hit[indices]).reshape(-1, w).sum(1)
                stat = out["panels"]["w" + str(w)]
                require(
                    stat["correct"] == len(indices) - int(failures.sum())
                    and stat["exact"] == int(sum(failures == 0))
                    and dict(Counter(map(str, failures))) == stat["wrong"],
                    "histogram",
                )
                require(
                    stat["n"] == len(failures)
                    and stat["ideal"]
                    == min(len(failures), stat["exact"] + len(failures) // 10),
                    "repair bound",
                )
            if name in ("S-M42", "L-A42", "L-C42", "F-M42", "F-A42"):
                streams = Counter()
                errors = Counter()
                for i in ix:
                    r = rows[i]
                    streams[r["factor"] + ">" + acts[i]] += 1
                    if not hit[i]:
                        errors[r["factor"]] += 1
                        key = name + "-" + r["factor"]
                        if key not in examples:
                            examples[key] = dict(
                                id=r["id"],
                                q=r["q"],
                                frags=r["frags"],
                                execution=r["execution"],
                                pred=acts[i],
                                prob=prob[i].tolist(),
                                sets=r["sets"],
                                S=sel[i],
                                L=choose(r["q"], r["h"]),
                            )
                failures = [
                    sum(not hit[i] for i in g)
                    for g in group(ix, lambda i: rows[i]["request"]).values()
                ]
                # Only direct vs tool on the skip branch can differ between execution and routing.
                repaired = {
                    k: sum(
                        all(rows[i]["factor"] == k or hit[i] for i in g)
                        for g in group(ix, lambda i: rows[i]["request"]).values()
                    )
                    for k in sorted({rows[i]["factor"] for i in ix})
                }
                supplemental[name] = dict(
                    predictions=streams,
                    errors=errors,
                    if_fix_one_factor=repaired,
                    wrong_on_failed=sum(failures)
                    / max(1, sum(i > 0 for i in failures)),
                )
        n = len(store.files)
    return dict(
        predictions=n * len(rows),
        methods=n,
        primary=len(reps),
        exact_first_matching_L=corrected,
        partial_fragments=split,
        system=supplemental,
        errors=examples,
    )


def timing(dev):
    root = EV / ("r45" if dev else "r46")
    reference = {}
    for s in ["dev"] if dev else ["A", "B"]:
        rows = flatten(requests(s))
        with np.load((EV / "r44" if dev else R) / (s + "-prob.npz")) as src:
            for arm in ("LA", "SM"):
                p = src[arm[0] + "-" + arm[1] + "42"]
                pred = decode(p)
                for uid, g in group(
                    range(len(rows)), lambda i: rows[i]["request"]
                ).items():
                    if rows[g[0]]["kind"] == "system":
                        reference[arm, uid] = ([pred[i] for i in g], p[g])
    runs = {}
    prior = {}
    for path in sorted(root.glob("??-*-?.json")):
        t = read(path)
        arm = t["arm"]
        require(
            t["order"] == prior.setdefault(t["seed"], t["order"]), "different requests"
        )
        rows = t["hot"]
        require(
            len(rows) == len({r["id"] for r in rows}) == (64 if dev else 2160), "volume"
        )
        delta = []
        short_changes = []
        miss = 0
        largest = 0
        for r in rows:
            if not r["aligned"] or r["reason"]:
                miss += 1
            if r["panel"] == "short":
                if prior.setdefault((arm, r["id"]), r["actions"]) != r["actions"]:
                    short_changes.append(r["id"])
                continue
            actions, p = reference[arm, r["id"]]
            if r["actions"] != actions:
                delta.append(r["id"])
            if r["probs"]:
                largest = max(largest, float(abs(p - np.asarray(r["probs"])).max()))
        for k, g in group(rows, lambda r: r["panel"]).items():
            ms = sorted(x["ms"] for x in g)
            require(
                t["summary"][k]["quantiles"][1] == ms[math.ceil(0.95 * len(ms)) - 1],
                "nearest rank",
            )
        runs[path.stem] = dict(
            n=len(rows),
            cold_first=t["warm"][0]["ms"],
            load=t["load_s"],
            peak=t["rss_bytes"],
            driver=t["driver_max"],
            changes=delta,
            short_changes=short_changes,
            projection_or_failure=miss,
            max_prob_delta=largest,
            panels=t["summary"],
        )
    require(len(runs) == (4 if dev else 6), "incomplete replay")
    return runs


if __name__ == "__main__":
    verify()
    if sys.argv[1] == "quality":
        data = {s: validate(s) for s in ("dev", "A", "B")}
        print(
            [
                (
                    s,
                    r["methods"],
                    r["predictions"],
                    r["exact_first_matching_L"]["exact"],
                    len(r["partial_fragments"]),
                )
                for s, r in data.items()
            ]
        )
        save(R / "quality-audit.json", data)
    else:
        data = {s: timing(s == "dev") for s in ("dev", "confirm")}
        save(R / "timing-audit.json", data)
        for s in data.values():
            for k, r in s.items():
                print(
                    k,
                    len(r["changes"]),
                    r["projection_or_failure"],
                    len(r["short_changes"]),
                    r["max_prob_delta"],
                )
