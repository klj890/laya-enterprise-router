"""Independent replay from raw probabilities. No model imports or tuning."""

import math
import gzip
import json
from collections import Counter
import numpy as np
from r64_panel import (
    D,
    ROOT,
    EV,
    OLD,
    NEW,
    STATES,
    SOURCES,
    load,
    read,
    write,
    sha,
    group,
    build,
    blind,
    validate,
)


def actions(p):
    assert (
        p.shape[1] == 4
        and np.isfinite(p).all()
        and np.min(p) >= 0
        and np.max(abs(p.sum(1) - 1)) < 1e-5
    )
    a, b, c, d = p.T
    return np.where(
        (a >= b + c) & (a >= d), 0, np.where(d > b + c, 3, np.where(b >= c, 1, 2))
    )


def cue_check():
    from r71_cue import subset, cue

    train = json.loads(gzip.decompress((EV / "r52/train.json.gz").read_bytes()))[
        "train"
    ]
    test = read(D / "cue.json")
    assert sha(ROOT / "scripts/r71_cue.py") == test["code"]
    assert sha(ROOT / "docs/plans/r71-cue.md") == test["plan"]
    stats = test["results"]
    qmap = group([r for r in train if r["part"] == "fit"], lambda r: r["q"])
    assert all(
        len({x["execution"] == "live_tool" for x in g}) == 1 for g in qmap.values()
    )
    assert (
        Counter(f"{cue(q)}-{g[0]['execution'] == 'live_tool'}" for q, g in qmap.items())
        == stats["unique_q"]
    )
    rows = subset()
    assert len(rows) == 1152
    untouched = np.array([not cue(r["q"]) for r in rows])
    with np.load(D / "cue-p.npz", allow_pickle=False) as f:
        assert len(f.files) == 12
        for k, p in f.items():
            name = k.removesuffix("-off")
            t = actions(p)
            if name != k:
                assert np.array_equal(t[untouched], actions(f[name])[untouched])
            ref = stats[name]["original" if name == k else "off"]
            assert len(t) == len(rows)
            assert ref["wrong_tool"] == sum(
                a == 2 and r["execution"] == "retrieve"
                for a, r in zip(t[:384], rows[:384])
            )
            assert ref["tool"] == sum(
                a == 2 and r["execution"] == "live_tool"
                for a, r in zip(t[384:], rows[384:])
            )
    return 12 * len(rows)


def main():
    for name in ("design", "lock"):
        for p, h in read(D / (name + ".json")).items():
            assert sha(ROOT / p) == h, p
    data = load()
    assert data["fresh"] == sum((build(s)[0] for s in SOURCES), [])
    rows, packet = blind(data["fresh"])
    import hashlib

    assert (
        hashlib.sha256(packet.encode()).hexdigest() == read(D / "review.json")["packet"]
    )
    review = read(D / "second.json")
    assert [
        i for i, r in enumerate(rows) if review[str(i)] != r["execution"][0].upper()
    ] == [r["i"] for r in read(D / "review.json")["disputes"]]
    flagged = {rows[i]["family"] for i in (23, 108, 157, 237, 253, 321, 342, 357, 362)}
    info = read(D / "infer.json")
    outputs = read(D / "summary.json")
    total = 0
    primary = {}
    drift = {}
    for s, rr in data.items():
        path = D / (s + "-p.npz")
        assert sha(path) == info["scores"][s]
        idx = group(
            [i for i, r in enumerate(rr) if r["kind"] == "system" and r["width"] == 8],
            lambda i: rr[i]["rid"],
        )
        cells = group(
            [
                i
                for i, r in enumerate(rr)
                if r.get("style") == "q" and r.get("index") == "plain"
            ],
            lambda i: rr[i]["family"],
        )
        y = np.array(
            [
                ["retrieve", "direct", "live_tool", "clarify"].index(r["execution"])
                for r in rr
            ]
        )
        with np.load(path, allow_pickle=False) as f:
            assert set(f.files) == set(outputs) and len(outputs) == 66
            for k, p in f.items():
                t = actions(p)
                hit = t == y
                assert len(t) == len(rr)
                total += len(t)
                if s == "fresh":
                    assert len(cells) == 96 and all(
                        len(g) == 4 and {rr[i]["kind"] for i in g} == set(STATES)
                        for g in cells.values()
                    )
                    primary[k] = {name for name, g in cells.items() if hit[g].all()}
                    assert len(primary[k]) == outputs[k]["fresh"]["q_plain"]
                    for tag in ("neutral", "echo"):
                        grid = group(
                            [
                                i
                                for i, r in enumerate(rr)
                                if r["style"] == "q" and r["index"] == tag
                            ],
                            lambda i: rr[i]["family"],
                        )
                        assert (
                            sum(int(hit[g].all()) for g in grid.values())
                            == outputs[k]["fresh"]["q_" + tag]
                        )
                if s == "regression":
                    stats = outputs[k]["regression"]
                    assert len(idx) == 96 and all(len(g) == 8 for g in idx.values())
                    assert (
                        sum(int(hit[g].all()) for g in idx.values()) == stats["exact"]
                    )
                    assert (
                        sum(int(hit[g].sum()) for g in idx.values())
                        == stats["buckets"]["8"][2]
                    )
                    if k.startswith("old-"):
                        previous = {}
                        from r54_panel import inputs

                        old = inputs()
                        for src in ("Coast", "Peak"):
                            with np.load(EV / "r62" / (src + "-p.npz")) as arch:
                                z = actions(arch["plus-8-" + k.split("-")[1]])
                            previous.update(
                                {r["id"]: v for r, v in zip(old[src], z, strict=True)}
                            )
                        drift[k] = [
                            r["id"]
                            for r, u in zip(rr, t, strict=True)
                            if r["id"] in previous and u != previous[r["id"]]
                        ]
    base = primary[OLD]
    new = primary[NEW]
    wins = len(new - base)
    losses = len(base - new)
    n = wins + losses
    p = (
        sum(
            math.comb(n, j)
            for j in range(n + 1)
            if j <= min(wins, losses) or j >= max(wins, losses)
        )
        / 2**n
    )
    ref = read(D / "paired.json")[NEW]["fresh_q_plain"]
    assert (wins, losses, p) == (ref["won"], ref["lost"], ref["p"])
    traces = read(D / "timing.json")
    latency = read(D / "latency.json")
    timed = {r["id"] for r in read(D / "timed.json")}
    assert len(traces["trials"]) == 6 and len(timed) == 144
    for doc in traces["trials"]:
        assert (
            len(doc["warm"]) == 5
            and len(doc["hot"]) == 144
            and {v["id"] for v in doc["hot"]} == timed
        )
        for w in [1, 2, 4, 8]:
            times = sorted(r["ms"] for r in doc["hot"] if r["n"] == w)
            ids = (47, 91, 95) if w == 1 else (7, 15, 15)
            assert [times[j] for j in ids] == latency[doc["path"]][doc["rep"]][
                "widths"
            ][str(w)]["ms"]
    split = {}
    for s in SOURCES:
        for r in validate(s):
            split.setdefault(
                "digits" if any(x.isdigit() for x in r["value"]) else "other", set()
            ).add(r["family"])
    split["exclude_review_notes"] = set.union(*split.values()) - flagged
    out = dict(
        total=total,
        cue_predictions=cue_check(),
        old=len(base),
        new=len(new),
        wins=wins,
        losses=losses,
        p=p,
        drift=drift,
        diagnostic={k: [len(g), len(base & g), len(new & g)] for k, g in split.items()},
        hot=864,
        warm=30,
    )
    write(D / "audit.json", out)
    print(str(out)[:400])


if __name__ == "__main__":
    main()
