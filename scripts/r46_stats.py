"""Registered paired effects. All intervals are descriptive under shared templates."""

import math
import numpy as np
from r41_cases import EV, SEEDS, save, read, requests, sha, require, group

R = EV / "r46"


def exact(w, loss):
    n = w + loss
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, loss) + 1)) / (2**n))


def interval(d, strata):
    if len(d) < 30:
        return None
    rng = np.random.default_rng(20260928)
    dif = np.zeros(10000)
    for _, ix in sorted(group(range(len(d)), lambda i: strata[i]).items()):
        z = np.array(d)[ix]
        dif += z[rng.integers(len(ix), size=(10000, len(ix)))].sum(1)
    return np.quantile(dif / len(d), [0.025, 0.975]).tolist()


def contrast(data, a, b, kind, field, disputed):
    pairs = []
    for s, tables in data.items():
        for f, t in tables[a][kind].items():
            x = t[field]
            y = tables[b][kind][f][field]
            pairs.append(
                (
                    s,
                    t["domain"],
                    t.get("axis", ""),
                    float(x),
                    float(y),
                    int(f in disputed),
                )
            )

    def summary(block):
        diff = [r[3] - r[4] for r in block]
        win = sum(t > 0 for t in diff)
        loss = sum(t < 0 for t in diff)
        n = len(block)
        unknown = sum(t[5] for t in block)
        clean = sum(t[3] - t[4] for t in block if not t[5])
        return dict(
            n=n,
            candidate=sum(t[3] for t in block),
            reference=sum(t[4] for t in block),
            wins=win,
            losses=loss,
            delta=sum(diff) / n,
            ci=interval(diff, [t[:2] for t in block]),
            p=exact(win, loss) if field == "both" else None,
            disputes=unknown,
            worst_best=[(clean - unknown) / n, (clean + unknown) / n],
        )

    out = summary(pairs)
    for key, i in [("sources", 0), ("domains", 1), ("axis", 2)]:
        if key == "axis" and kind != "quad":
            continue
        out[key] = {k: summary(g) for k, g in group(pairs, lambda t: t[i]).items()}
    blocks = group(pairs, lambda t: t[:3])
    diffs = [sum(r[3] - r[4] for r in v) / len(v) for v in blocks.values()]
    out["block_sensitivity"] = dict(
        n=len(diffs),
        positive=sum(t > 0 for t in diffs),
        negative=sum(t < 0 for t in diffs),
        min=min(diffs),
        max=max(diffs),
        ci=interval(diffs, [k[:2] for k in blocks]),
    )
    return out


def main():
    from r46_lock import verify

    verify()
    fs = {}
    disputed = set()
    decomp = {}
    for s in "AB":
        src = R / (s + "-families.json")
        m = read(R / (s + "-metrics.json"))
        require(
            sha(src) == m["family_sha"] and sha(R / (s + "-prob.npz")) == m["raw_sha"],
            "predictions",
        )
        fs[s] = read(src)
        issues = {x[0] for x in read(R / (s + "-agreement.json"))["disagreements"]}
        disputed.update(
            r["family"]
            for r in requests(s)
            if r["id"] in issues and (r["kind"] != "quad" or r["primary"])
        )
        for z in SEEDS:
            for w in "1248":
                for field in ("exact", "correct", "route_exact"):

                    def get(a):
                        return m["metrics"][a + str(z)]["panels"]["w" + w][field]

                    la, lm, sa, sm = map(get, ("L-A", "L-M", "S-A", "S-M"))
                    decomp[f"{s}-{z}-{w}-{field}"] = [
                        sa - la,
                        lm - la,
                        sm - sa - lm + la,
                        sm - la,
                    ]
    stats = {}
    for z in SEEDS:
        for a, b, kind, fields in [
            (
                "F-M",
                "F-A",
                "quad",
                ["both", "direct", "retrieve", "all4", "sham", "switch", "stable"],
            ),
            (
                "F-M",
                "F-A",
                "system",
                ["exact", "recover_target", "tool", "wrong_skip", "unfinished"],
            ),
            (
                "S-M",
                "L-A",
                "system",
                [
                    "exact",
                    "route_exact",
                    "recover_target",
                    "tool",
                    "wrong_skip",
                    "unfinished",
                ],
            ),
            (
                "S-M",
                "L-C",
                "system",
                [
                    "route_exact",
                    "recover_route",
                    "tool_route",
                    "wrong_skip",
                    "unfinished",
                ],
            ),
        ]:
            stats[f"{a}_{b}_{kind}_{z}"] = {
                k: contrast(fs, a + str(z), b + str(z), kind, k, disputed)
                for k in fields
            }
    save(
        R / "comparisons.json",
        dict(
            code=sha(__file__),
            stats=stats,
            decomposition=decomp,
            disputed=sorted(disputed),
        ),
    )
    for k, r in stats.items():
        t = next(iter(r.values()))
        print(k, t["candidate"], t["reference"], t["delta"], t["ci"], t["p"])


if __name__ == "__main__":
    main()
