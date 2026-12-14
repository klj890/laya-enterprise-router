"""Family-level action, event and performance analyses. No fitting."""

from collections import Counter
from statistics import median
import math
import numpy as np
from r113_data import D, AUTH, DOM, RAW, TAGS, Y, GROUPS, read, write, get, sha

BASE = "R92"
MAIN = "event-direction-42"
CATS = "RDTC"


def decode(p):
    v = np.column_stack([p[:, 0], p[:, 1] + p[:, 2], p[:, 3]]).argmax(1)
    return np.where(
        v == 0, "R", np.where(v == 2, "C", np.where(p[:, 1] >= p[:, 2], "D", "T"))
    )


def joint(hit):
    return np.stack(
        [hit[:, [TAGS.index(j) for j in tags]].all(1) for tags in GROUPS.values()],
        axis=1,
    )


def endpoint(a):
    return joint(a)[:, :3].mean(1)


def effects(delta):
    rng = np.random.default_rng(12001)
    ids = rng.integers(0, 6, size=(10000, 24, 6)) + 6 * np.arange(24)[None, :, None]
    draws = delta[ids].mean((1, 2))
    total = 1
    for i in range(0, 99999, 2500):
        signs = rng.integers(0, 2, (min(2500, 99999 - i), 144)) * 2 - 1
        total += int((abs(signs @ delta) >= abs(delta.sum()) - 1e-10).sum())
    sd = float(delta.std(ddof=1))
    return dict(
        delta=float(delta.mean()),
        ci=np.percentile(draws, [2.5, 97.5]).tolist(),
        p=total / 100000,
        win=int((delta > 0).sum()),
        loss=int((delta < 0).sum()),
        tie=int((delta == 0).sum()),
        sd=sd,
        n5=math.ceil(((1.96 + 0.842) * sd / 0.05) ** 2),
    )


def timing(data, rs):
    raw = read(D / "timing.json")
    assert raw["lock"] == sha(D / "lock.json") and len(raw["trials"]) == 15
    result = {}
    for arm in ("R92", "legacy", "tail", "event", "semantic"):
        key = arm if arm == "R92" else arm + "-direction-42"
        ts = [v for v in raw["trials"] if v["arm"] == arm]
        ref = {r["id"]: a for r, a in zip(rs, data[key][:4176], strict=True)}
        hot = [x for t in ts for x in t["hot"]]
        obs = dict(
            load=median(t["load"] for t in ts),
            first=median(t["first"]["ms"] for t in ts),
            allocated=max(t["allocated"] for t in ts),
            driver=max(t["driver"] for t in ts),
            rss=max(t["peak_rss_process"] for t in ts),
            changed=[x["id"] for x in hot if x["n"] == 1 and x["y"] != ref[x["id"]]],
        )
        assert Counter(x["n"] for x in hot) == {1: 432, 2: 48, 4: 48, 8: 48}
        for n in (1, 2, 4, 8):
            a = [x for x in hot if x["n"] == n]
            ms = [x["ms"] for x in a]
            obs[str(n)] = dict(
                n=len(ms),
                ms=np.percentile(ms, [50, 95, 99]).tolist(),
                rps=1000 / float(np.mean(ms)),
                rep95=[
                    float(np.percentile([x["ms"] for x in t["hot"] if x["n"] == n], 95))
                    for t in ts
                ],
                **{
                    k: float(np.mean([x[k] for x in a]))
                    for k in ["plan", "encode", "readout", "texts", "calls", "tokens"]
                },
            )
        result[arm] = obs
    return result


def score(rows, a):
    y = np.array([r["y"] for r in rows])
    mask = y == a
    hit = mask[:4176].reshape(144, 29)
    predictions = a[:4176].reshape(144, 29)
    truth = y[:4176]
    assert "".join(truth) == Y * 144
    cm = [[int(((truth == i) & (a[:4176] == j)).sum()) for j in CATS] for i in CATS]
    correct = joint(hit)
    f = endpoint(hit)

    def slice_by(field):
        groups = np.array([r[field] for r in rows[:4176:29]])
        return {
            str(k): [float(f[groups == k].mean()), float(hit[groups == k].mean())]
            for k in sorted(set(groups))
        }

    def invariance(i, j):
        left, r = TAGS.index(i), TAGS.index(j)
        return [
            int((predictions[:, left] == predictions[:, r]).sum()),
            int((hit[:, left] & hit[:, r]).sum()),
        ]

    old = mask[4176 + 720 :]
    by_request = {}
    for r, z in zip(rows[-768:], old, strict=True):
        by_request.setdefault(r["family"], []).append(z)
    assert len(by_request) == 96 and all(len(x) == 8 for x in by_request.values())
    return dict(
        primary=float(f.mean()),
        family=f.tolist(),
        groups=dict(zip(GROUPS, correct.sum(0).tolist(), strict=True)),
        states=dict(zip(TAGS, hit.sum(0).tolist(), strict=True)),
        cm=cm,
        n=int(hit.sum()),
        raw=int(hit[:, : len(RAW)].sum()),
        aug=int(hit[:, len(RAW) :].sum()),
        false_tool=int(((truth != "T") & (a[:4176] == "T")).sum()),
        three=int(
            sum(
                x == z or (x in "DT" and z in "DT")
                for x, z in zip(a[:4176], truth, strict=True)
            )
        ),
        old=int(mask[4176:-768].sum()),
        eight=int(old.sum()),
        whole=sum(all(x) for x in by_request.values()),
        by_author=slice_by("author"),
        by_domain=slice_by("domain"),
        stable={
            j: invariance("good", j)
            for j in ["distract", "quote", "neg", "keep", "mix_good", "typo_good"]
        },
    )


def trace_stats(rows, data):
    trace = get(D / "trace.gz")
    out = {}
    for j in TAGS:
        ids = [i for i, r in enumerate(rows) if r["tag"] == j]

        def agree(k):
            return [i for i in ids if rows[i][k] == trace[i][k]]

        applicable = [i for i in ids if rows[i]["support"]]
        who = [
            i
            for i in ids
            if rows[i]["target"] and j in ("one", "pick", "again", "choose", "switch")
        ]

        def matched(i):
            lines = rows[i]["h"].splitlines()
            t = trace[i]["target"]
            return (
                t > 0
                and rows[i]["target"] in lines[t - 1]
                and not all(rows[i][k] in lines[t - 1] for k in ("a", "b"))
            )

        ok = set(agree("support")) & set(agree("event"))
        out[j] = dict(
            support=len(agree("support")),
            present=len(applicable),
            event=len(agree("event")),
            target_n=len(who),
            target=sum(matched(i) for i in who),
            both=len(ok),
            both_action=sum(int(data[MAIN][i] == rows[i]["y"]) for i in ok),
        )
    return out


def main():
    record = read(D / "infer.json")
    assert record["outputs"] == sha(D / "scores.npz") and record["lock"] == sha(
        D / "lock.json"
    )
    panel = get(D / "panel.gz")
    assert [(r["author"], r["domain"]) for r in panel[::29]] == [
        (s, d) for s in AUTH for d in DOM for _ in range(6)
    ]
    rows = panel + get(D / "old.gz")
    with np.load(D / "scores.npz", allow_pickle=False) as z:
        data = {k: decode(z[k]) for k in z.files}
    result = {k: score(rows, a) for k, a in data.items()}
    t = timing(data, panel)
    a, b = result[BASE], result[MAIN]
    delta = np.array(b["family"]) - a["family"]
    stats = effects(delta)
    guard = dict(
        primary=stats["delta"] >= 0.05 and stats["p"] < 0.05,
        components=all(b["groups"][j] >= a["groups"][j] for j in list(GROUPS)[:3]),
        seeds=all(
            result[f"event-direction-{seed}"]["primary"] > a["primary"]
            for seed in (42, 17, 73)
        ),
        new=b["n"] >= a["n"] - 0.02 * 4176,
        old=b["old"] >= a["old"] - 0.02 * 720,
        eight=b["eight"] >= a["eight"] - 0.02 * 768,
        tool=b["false_tool"] <= a["false_tool"] + 0.02 * 3744,
        latency=t["event"]["1"]["ms"][1] <= 1.2 * t[BASE]["1"]["ms"][1],
    )
    write(D / "latency.json", t)
    write(
        D / "paired.json",
        dict(
            lock=record["lock"],
            stats=stats,
            guard=guard,
            passed=all(guard.values()),
            trace=trace_stats(panel, data),
            scores=result,
        ),
    )


if __name__ == "__main__":
    main()
