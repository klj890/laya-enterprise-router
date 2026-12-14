"""Family-paired primary inference and timing summaries, without model selection."""

import itertools
import math
import numpy as np
from r103_unified import (
    ARMS,
    D,
    HEADS,
    PRIMARY,
    ORDER,
    route,
    read,
    write,
    load,
    sha,
)

GROUPS = dict(
    material="valid mention wrong expired",
    referent="none one two pick",
    rule="s valid",
    live="l live_valid",
    mixed="mix mix_valid",
    clean_noise="s mix valid mix_valid",
    withdraw="valid revoke restore",
    selection="pick unpick repick",
    irrelevant="valid unrelated quote",
    order="wrong_first wrong_last",
    joint="s valid l live_valid revoke restore two pick unpick repick",
)


def ci(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def holm(ps):
    out = np.empty(len(ps))
    prev = 0.0
    for i, j in enumerate(np.argsort(ps)):
        prev = min(1.0, max(prev, (len(ps) - i) * ps[j]))
        out[j] = prev
    return out.tolist()


def paired(values, domains):
    rng = np.random.default_rng(109112)
    groups = [np.where(domains == g)[0] for g in sorted(set(domains))]
    indexes = np.column_stack([rng.choice(a, (10000, len(a))) for a in groups])
    samples = values[indexes].mean(1)
    pairs = list(itertools.combinations(range(values.shape[1]), 2))
    delta = np.stack([values[:, i] - values[:, j] for i, j in pairs], axis=1)
    observed = delta.sum(0)
    count = np.ones(len(pairs), int)
    for n in range(0, 99999, 2500):
        flips = 2 * rng.integers(2, size=(min(99999 - n, 2500), len(values))) - 1
        count += (abs(flips @ delta) >= abs(observed) - 1e-10).sum(0)
    ps = count / 100000
    result = {}
    for col, ((i, j), adj) in enumerate(zip(pairs, holm(ps), strict=True)):
        d = delta[:, col]
        sd = float(np.std(d, ddof=1))
        result[ARMS[i] + "-" + ARMS[j]] = dict(
            delta=float(d.mean()),
            ci=ci(samples[:, i] - samples[:, j]),
            p=float(ps[col]),
            holm=adj,
            win=int((d > 1e-10).sum()),
            loss=int((d < -1e-10).sum()),
            sd=sd,
            n5=math.ceil(((3.124 + 0.842) * sd / 0.05) ** 2),
        )
    return samples, result


def describe(rows, raw, drop):
    main = np.array([r["kind"] in PRIMARY for r in rows])
    y = np.array([route(r["y"]) for r in rows])
    p = np.array([route(c) for c in raw])
    ok = p == y
    correct = ok.reshape(48, -1)

    def group(a, names):
        return int(a[:, [ORDER.index(v) for v in names.split()]].all(1).sum())

    def ba(mask):
        return float(np.mean([ok[mask & (y == i)].mean() for i in "RSC"]))

    scores = np.mean(
        [
            correct[:, [i for i in range(len(PRIMARY)) if y[i] == v]].mean(1)
            for v in "RSC"
        ],
        axis=0,
    )
    assert abs(ba(main) - scores.mean()) < 1e-10

    def slices(field, exclude=False):
        v = np.array([r[field] for r in rows])
        return {j: ba(main & ((v == j) ^ exclude)) for j in sorted(set(v))}

    lens = np.array([len(r["q"]) for r in rows])
    by_length = {}
    for name, m in [
        ("short", lens <= 15),
        ("middle", (lens > 15) & (lens <= 25)),
        ("long", lens > 25),
    ]:
        by_length[name] = [int(ok[m & main].sum()), int((m & main).sum())]
    cm = [[int(((p == j) & (y == i) & main).sum()) for j in "RSC"] for i in "RSC"]
    out = dict(
        ba=ba(main),
        micro=int(ok[main].sum()),
        stress=int(ok[~main].sum()),
        cm=cm,
        family=scores.tolist(),
        by_author=slices("author"),
        by_domain=slices("domain"),
        length=by_length,
        leave_out=slices("domain", True),
        sensitivity=ba(main & np.array([r["family"] not in drop for r in rows])),
        states=dict(zip(ORDER, correct.sum(0).tolist(), strict=True)),
        pairs={k: group(correct, v) for k, v in GROUPS.items()},
    )
    if set(raw) <= set("RDTC"):
        gt = np.array([r["y"] for r in rows])
        pred = np.array(list(raw))
        right = (gt == pred).reshape(48, -1)
        out.update(
            four=int((pred[main] == gt[main]).sum()),
            cm4=[
                [int(((pred == j) & (gt == i) & main).sum()) for j in "RDTC"]
                for i in "RDTC"
            ],
            four_pairs={k: group(right, v) for k, v in GROUPS.items()},
            states4=dict(zip(ORDER, right.sum(0).tolist(), strict=True)),
        )
    return out


def timing(data):
    trials = read(D / "timing.json")["trials"]
    assert len(trials) == 24
    result = {}
    for k in ARMS:
        tt = [t for t in trials if t["k"] == k]
        ref = dict(zip([r["id"] for r in load()], data[k], strict=True))
        o = [v for t in tt for v in t["hot"]]
        block = dict(
            load_s=[t["load_s"] for t in tt],
            first_ms=[t["first"]["ms"] for t in tt],
            max_allocated=max(t["allocated"] for t in tt),
            serial_changes=[
                v["id"] for v in o if v["n"] == 1 and ref[v["id"]] != v["y"]
            ],
        )
        for n in [1, 2, 4, 8]:
            vs = [v for v in o if v["n"] == n]
            assert len(vs) == (288 if n == 1 else 48) and all(
                len(v["y"]) == n and v["calls"] == 1 for v in vs
            )
            times = [v["ms"] for v in vs]
            block[str(n)] = dict(
                n=len(vs),
                ms=np.percentile(times, [50, 95, 99]).tolist(),
                rps=1000 / float(np.mean(times)),
                plan=float(np.median([v["plan"] for v in vs])),
                cpu=float(np.median([v["readout"] for v in vs])),
                rep95=[
                    float(np.percentile([v["ms"] for v in t["hot"] if v["n"] == n], 95))
                    for t in tt
                ],
            )
        result[k] = block
    return result


def main():
    from verify_unified_cycle import score_inputs

    score_inputs()
    rows = load()
    lock = sha(D / "lock.json")
    data = {}
    for k in ARMS:
        d = read(D / (k + ".json"))
        assert d["lock"] == lock
        data[k] = d["pred"]
        if k in HEADS:
            assert d["historical"]["changed"] == 0
    data["policy"] = read(D / "run3.json")["default"]
    boundary = read(D / "review.json")
    drop = {
        j.split("/")[0]
        for j in boundary["boundary"] + [v["id"] for v in boundary["differences"]]
    }
    scores = {k: describe(rows, y, drop) for k, y in data.items()}
    x = np.array([scores[k]["family"] for k in ARMS]).T
    samples, pairs = paired(x, np.array([r["domain"] for r in rows[:: len(ORDER)]]))
    for i, k in enumerate(ARMS):
        scores[k]["ci"] = ci(samples[:, i])
    t = timing(data)
    pareto = [
        k
        for k in ARMS
        if not any(
            (
                scores[a]["ba"] >= scores[k]["ba"]
                and t[a]["1"]["ms"][1] <= t[k]["1"]["ms"][1]
                and (
                    scores[a]["ba"] > scores[k]["ba"]
                    or t[a]["1"]["ms"][1] < t[k]["1"]["ms"][1]
                )
            )
            for a in ARMS
        )
    ]
    write(
        D / "paired.json",
        dict(
            lock=lock, excluded=sorted(drop), results=scores, pairs=pairs, pareto=pareto
        ),
    )
    write(D / "latency.json", t)


if __name__ == "__main__":
    main()
