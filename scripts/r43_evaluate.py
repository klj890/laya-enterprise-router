"""Fixed quality panels and paired family observations for dev and confirmation."""

from collections import Counter
import math
import sys
import numpy as np
import torch
from r41_cases import (
    EV,
    DIR,
    E,
    SEEDS,
    group,
    requests,
    route,
    read,
    save,
    digest,
    sha,
    require,
)
from r42_vectors import text
from r42_mechanism import baseline, paired
from r37_fit import head
from r43_heads import restore, predict, make_x, act
from r44_selector import complete, accuracy

R3 = ("retrieve", "skip", "clarify")


def calibration(p, y, w):
    w = w / w.sum()
    target = np.eye(p.shape[1])[y]
    conf = p.max(1)
    hit = p.argmax(1) == y
    bucket = np.minimum(9, (conf * 10).astype(int))
    bins = []
    for j in range(10):
        ix = bucket == j
        mass = float(w[ix].sum())
        bins.append(
            [
                int(ix.sum()),
                mass,
                float(w[ix] @ conf[ix] / mass) if mass else None,
                float(w[ix] @ hit[ix] / mass) if mass else None,
            ]
        )
    return dict(
        nll=float(-w @ np.log(np.maximum(p[np.arange(len(y)), y], 1e-30))),
        brier=float(w @ ((p - target) ** 2).sum(1)),
        ece=sum(m * abs(a - b) for n, m, a, b in bins if n),
        bins=bins,
        missing=0,
    )


def panel(rows, ix, actions, p):
    old = p.shape[1] == 3
    labels = R3 if old else E
    sub = [rows[i] for i in ix]
    target = [r["action" if old else "execution"] for r in sub]
    pred = [actions[i] for i in ix]
    good = [int(u == v) for u, v in zip(target, pred, strict=True)]
    cm = Counter(a + ">" + b for a, b in zip(target, pred, strict=True))
    cm3 = Counter(route(a) + ">" + route(b) for a, b in zip(target, pred, strict=True))
    fam = group(range(len(sub)), lambda i: sub[i]["request"])
    wrong = Counter(sum(1 - good[i] for i in g) for g in fam.values())
    route_hits = sum(
        all(route(pred[i]) == route(target[i]) for i in g) for g in fam.values()
    )
    n = len(fam)
    c = wrong[0]
    y = [labels.index(a) for a in target]
    w = np.array([1 / r["width"] for r in sub])
    prob = p[ix].astype(float)
    details = dict(
        correct=sum(good),
        tasks=len(sub),
        exact=c,
        n=n,
        route_exact=route_hits,
        wrong=wrong,
        confusion=cm,
        route_confusion=cm3,
        ideal=min(n, c + n // 10),
        repairs=max(0, math.ceil(0.8 * n) - c),
        probability=calibration(prob, y, w),
    )
    if not old:
        details["route_probability"] = calibration(
            np.stack([prob[:, 0], prob[:, 1] + prob[:, 2], prob[:, 3]], 1),
            [R3.index(route(a)) for a in target],
            w,
        )
    return details


def family_data(req, rows, actions, p):
    old = p.shape[1] == 3
    collapsed = p if old else np.stack([p[:, 0], p[:, 1] + p[:, 2], p[:, 3]], 1)
    q = paired(req, rows, dict(actions=actions, prob=collapsed))
    # Strict execution (tool in place of direct is wrong) even though odds use skip.
    idx = {r["id"]: i for i, r in enumerate(rows)}
    for f, g in group(
        [r for r in req if r["kind"] == "quad"], lambda r: r["family"]
    ).items():
        h = q[f]
        ix = {(r["row"], r["col"]): idx[r["id"] + "#0"] for r in g}
        i = next(r["row"] for r in g if r["primary"])

        def ok(i, j):
            k = ix[i, j]
            return actions[k] == rows[k]["action" if old else "execution"]

        h.update(
            both=ok(i, i) and ok(i, 1 - i),
            all4=all(ok(a, b) for a in (0, 1) for b in (0, 1)),
            direct=ok(i, i),
            retrieve=ok(i, 1 - i),
            sham=ok(i, i) and ok(i, 2),
            stable=actions[ix[i, i]] == actions[ix[i, 2]],
            switch=actions[ix[i, i]] != actions[ix[i, 1 - i]],
            component=g[0]["component"],
        )
    system = {}
    for f, ii in group(
        [
            i
            for i, r in enumerate(rows)
            if r["width"] == 8 and r["kind"] not in ("quad", "pressure")
        ],
        lambda i: rows[i]["family"],
    ).items():
        kinds = group(ii, lambda i: rows[i]["kind"])
        orig = kinds["system"]

        def good(i):
            return actions[i] == rows[i]["action" if old else "execution"]

        def j3(i):
            return route(actions[i]) == rows[i]["action"]

        r = rows[orig[0]]
        t = dict(
            domain=r["domain"],
            component=r["component"],
            exact=int(all(map(good, orig))),
            route_exact=int(all(map(j3, orig))),
            wrong_skip=sum(
                rows[i]["action"] == "retrieve" and route(actions[i]) == "skip"
                for i in orig
            )
            / 3,
            tool=int(all(good(i) for i in orig if rows[i]["factor"] == "tool")),
            tool_route=int(all(j3(i) for i in orig if rows[i]["factor"] == "tool")),
            unfinished=0,
        )
        for k, g in kinds.items():
            fixed = [
                (i, j)
                for i, j in zip(orig, g, strict=True)
                if rows[i]["execution"] == rows[j]["execution"]
            ]
            changed = [
                (i, j)
                for i, j in zip(orig, g, strict=True)
                if rows[i]["execution"] != rows[j]["execution"]
            ]
            t[k + "_keep"] = sum(actions[i] == actions[j] for i, j in fixed) / len(
                fixed
            )
            t[k + "_correct_keep"] = sum(good(i) and good(j) for i, j in fixed) / len(
                fixed
            )
            if changed:
                t[k + "_target"] = sum(good(j) for i, j in changed) / len(changed)
                t[k + "_route"] = sum(j3(j) for i, j in changed) / len(changed)
                t[k + "_pair"] = sum(good(i) and good(j) for i, j in changed) / len(
                    changed
                )
        system[f] = t
    return dict(quad=q, system=system)


def evaluate(s):
    if s != "dev":
        from r46_lock import verify

        verify()
    root = EV / "r44" if s == "dev" else DIR[s]
    dest = root / (s + "-metrics.json")
    require(not dest.exists(), "already scored")
    req = requests(s)
    rows, v, hs, sel = complete(s)
    for k in "FLON":
        hs[k] = [text(r, k) for r in rows]
        sel[k] = [
            [j for j, f in enumerate(r["frags"]) if f in h.splitlines()]
            for r, h in zip(rows, hs[k], strict=True)
        ]
    panels = group(
        range(len(rows)),
        lambda i: "w" + str(rows[i]["width"])
        if rows[i]["kind"] == "system"
        else rows[i]["kind"],
    )
    for name, ids in group(panels["w8"], lambda i: rows[i]["factor"]).items():
        panels["factor_" + name] = ids
    for name, ids in group(
        panels["w8"],
        lambda i: "latin"
        if any(c.isascii() and c.isalpha() for c in rows[i]["q"])
        else "no_latin",
    ).items():
        panels[name] = ids
    evidence = {}
    for key, choices in sel.items():
        evidence[key] = {
            k: accuracy([rows[i] for i in ix], [choices[i] for i in ix])
            for k, ix in panels.items()
        }
        multi = [i for i in panels["pressure"] if min(map(len, rows[i]["sets"])) > 1]
        evidence[key]["multi_required"] = accuracy(
            [rows[i] for i in multi], [choices[i] for i in multi]
        )
    probs = {}
    metrics = {}
    families = {}
    for k, lst in hs.items():
        x = make_x(rows, v, lst)
        names = (
            list(read(EV / "r43/fit.json")["fits"])
            if k == "F"
            else [a + str(z) for a in ("A", "M") for z in SEEDS]
        )
        if k in "FLON":
            names.extend("C" + str(z) for z in SEEDS)
        for arm in names:
            key = k + "-" + arm
            if arm.startswith("C"):
                old = baseline(head(arm), v, rows, lst)
                p = np.asarray(old["prob"], dtype=np.float32)
                actions = old["actions"]
            else:
                p = predict(restore(arm), x)
                actions = [act(a) for a in p]
            probs[key] = p
            fam = family_data(req, rows, actions, p)
            families[key] = fam
            q = fam["quad"]
            summary = {
                a: sum(f[a] for f in q.values())
                for a in (
                    "both",
                    "all4",
                    "direct",
                    "retrieve",
                    "sham",
                    "stable",
                    "switch",
                    "direction",
                    "interaction",
                )
            }
            stats = {name: panel(rows, ix, actions, p) for name, ix in panels.items()}
            stats["wrong_only_skip"] = sum(
                bool(sel[k][i])
                and not set(sel[k][i]) & set().union(*rows[i]["sets"])
                and rows[i]["action"] == "retrieve"
                and route(actions[i]) == "skip"
                for i in panels["w8"]
            )
            metrics[key] = dict(quad=summary, panels=stats)
            if arm in ("A42", "M42", "C42"):
                print(
                    s,
                    key,
                    summary["both"],
                    stats["w8"]["exact"],
                    stats["w8"]["route_exact"],
                    stats["w8"]["correct"],
                    flush=True,
                )
    raw = root / (s + "-prob.npz")
    np.savez_compressed(raw, **probs)
    ff = root / (s + "-families.json")
    save(ff, families)
    save(
        dest,
        dict(
            metrics=metrics,
            evidence=evidence,
            raw_sha=sha(raw),
            family_sha=sha(ff),
            rows=digest(rows),
            code=sha(__file__),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    for s in sys.argv[1:]:
        evaluate(s)
