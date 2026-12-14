"""Independent gate checks and shortcut diagnostics, offline only."""

from math import comb
from collections import Counter
import numpy as np
from r93_fitdata import D, ROOT, NEW, OLD, read, write, IDENT, CUE
from r94_panel import check, load, blind, sha
from r52_evaluate import SEEDS


def actions(p):
    r, d, t, c = p.T
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)
    return np.where(
        r >= np.maximum(d + t, c), 0, np.where(c > d + t, 3, np.where(d >= t, 1, 2))
    )


def shortcuts(rows):
    def examples(items):
        d = {}
        for r in items:
            if r.get("form") not in (None, "same") or "/ref/" in r["rid"]:
                continue
            y = int(r["execution"] == "live_tool")
            q = r["q"]
            assert d.get(q, y) == y
            d[q] = y
        return d

    def features(q):
        hit = IDENT.search(q)
        return dict(
            lead="业务记录" if "业务记录" in q else "规程" if "规程" in q else "other",
            time=bool(CUE.search(q)),
            length=len(q) // 5,
            position="absent"
            if not hit
            else "front"
            if hit.start() < len(q) / 2
            else "back",
        )

    test = examples(rows)
    assert len(test) == 160 and sum(test.values()) == 80
    results = {}
    for name, arm in read(D / "extra.json")["arms"].items():
        train = examples(arm)
        assert len(train) == 384 and sum(train.values()) == 192
        items = {}
        for key in features(""):
            counts = {}
            for q, y in train.items():
                counts.setdefault(features(q)[key], Counter())[y] += 1

            def predict(q):
                c = counts.get(features(q)[key], Counter())
                return int(c[1] > c[0])

            items[key] = [
                sum(predict(q) == y for q, y in d.items()) for d in (train, test)
            ]
        # Screen single bigrams in training ONLY, report signed transfer on new questions.
        counts = Counter()
        for q, y in train.items():
            for g in {q[i : i + 2] for i in range(len(q) - 1)}:
                counts[g] += 2 * y - 1
        gram = min(counts, key=lambda b: (-abs(counts[b]), b))
        items["single_bigram"] = dict(
            gram=gram,
            present_live=counts[gram] > 0,
            hits=[
                sum(((gram in q) == (counts[gram] > 0)) == y for q, y in d.items())
                for d in (train, test)
            ],
        )
        results[name] = items
    return results


def main():
    for file in ("design.json", "lock.json"):
        for k, h in read(D / file).items():
            assert sha(ROOT / k) == h
    data = load()
    rows = data["natural"]
    assert check() == read(D / "review.json")
    full = read(D / "summary.json")
    scores = read(D / "paired.json")
    meta = read(D / "repack.json")
    text, packet = blind(rows)
    import hashlib

    assert meta["final_packet"] == hashlib.sha256(text.encode()).hexdigest()
    changed = "".join(text.splitlines()[i] + "\n" for i in meta["rechecked"])
    assert meta["changed_packet"] == hashlib.sha256(changed.encode()).hexdigest()
    assert all(
        read(D / "second.json")[k] == v
        for k, v in read(D / "changed-review.json").items()
    )
    omit = {packet[i][0][0]["family"] for i in meta["boundary_blind_indices"]}
    omit.update(r[0].split("/")[0] for r in check()["disputes"])
    families = sorted({r["family"] for r in rows})
    keep = [f not in omit for f in families]
    index = {r["id"]: i for i, r in enumerate(rows)}
    assert len(index) == 5280 and len(families) == 80

    def ids(names):
        return [[index[f + "/" + n] for n in names] for f in families]

    groups = dict(
        A=(ids(["same/s/valid", "swap/s/valid"]), [1, 0]),
        B=(ids(["same/l/valid", "swap/l/valid"]), [2, 2]),
        ref=(ids(["ref/ref/none", "ref/ref/one", "ref/ref/two"]), [3, 2, 3]),
        same_material=(
            ids(["same/s/" + h for h in ["valid", "mention", "wrong", "expired"]]),
            [1, 0, 0, 0],
        ),
    )
    values = {}
    sensitivity = {}
    with np.load(D / "natural-p.npz") as bank:
        assert len(bank) == len(full) == 51
        for k, p in bank.items():
            t = actions(p)
            v = {
                name: (t[np.array(ix)] == y).all(1) for name, (ix, y) in groups.items()
            }
            assert all(sum(a) == full[k]["natural"][name] for name, a in v.items())
            values[k] = v
            sensitivity[k] = {name: int(a[keep].sum()) for name, a in v.items()}
    for seed in SEEDS:
        for ep in groups:
            a, b = [values[k[:-2] + str(seed)][ep] for k in (OLD, NEW)]
            wins = int((~a & b).sum())
            losses = int((a & ~b).sum())
            pv = min(
                1,
                2 ** (1 - wins - losses)
                * sum(comb(wins + losses, i) for i in range(min(wins, losses) + 1)),
            )
            pair = scores[str(seed)]["natural_" + ep]
            assert (pair["won"], pair["lost"], pair["p"]) == (wins, losses, pv)
    replay = {}
    for part in sorted(set(data) - {"natural"}):
        name = part + "-p.npz"
        with np.load(D / name) as f, np.load(D.parent / "r92" / name) as previous:
            replay[part] = [
                int((actions(f[k]) != actions(previous[k])).sum())
                for k in [OLD[:-2] + str(seed) for seed in SEEDS]
            ]
    old, new = full[OLD], full[NEW]
    a, b = [r["natural"] for r in (old, new)]
    gates = {}
    for ep in ("A", "B"):
        field = "natural_" + ep
        v = scores["42"][field]
        gates[ep] = (
            v["p"] < 0.05
            and v["delta"] >= 0.1
            and all(x[field]["delta"] > 0 for x in scores.values())
            and all(b["source"][s][ep] > a["source"][s][ep] for s in ("Fern", "Mist"))
        )
    for k in ("same_static", "same_live", "same_material", "ref"):
        gates[k] = b[k] > a[k]
    gates["regression"] = (
        all(
            (new["reg"]["factor"][k] - old["reg"]["factor"][k]) / n >= -0.03
            for k, n in (("tool", 96), ("ambiguous", 192))
        )
        and (new["reg"]["buckets"]["8"][2] - old["reg"]["buckets"]["8"][2]) / 768
        >= -0.03
        and (new["role"]["bare_material"] - old["role"]["bare_material"]) / 64 >= -0.03
        and new["reg"]["exact"] >= old["reg"]["exact"]
        and (b["same_valid"] - a["same_valid"]) / 80 >= -0.03
    )
    latency = read(D / "latency.json")
    gates["time"] = all(
        v["1"]["ms"][1] <= 75
        and v["8"]["ms"][1] <= 100
        and not any(
            v[str(w)][key]
            for w in (1, 2, 4, 8)
            for key in ("drift", "failed", "calls_wrong")
        )
        for v in latency[NEW]
    )
    axes = ("same_static", "same_live", "ref", "same_material")
    matches = [
        k
        for k in read(D / "fit.json")["models"]
        if all(
            full[k]["natural"][j] > full[OLD[:-2] + k[-2:]]["natural"][j] for j in axes
        )
    ]
    write(
        D / "audit.json",
        dict(
            rows={k: len(v) for k, v in data.items()},
            predictions=len(full) * sum(len(r) for r in data.values()),
            replay=replay,
            excluded=sorted(omit),
            sensitivity=sensitivity,
            gates=gates,
            four_improved_same_seed=matches,
            passed=all(gates.values()),
            joint_p=max(scores["42"]["natural_" + ep]["p"] for ep in ("A", "B")),
            hot=sum(
                v[str(w)]["n"]
                for traces in latency.values()
                for v in traces
                for w in (1, 2, 4, 8)
            ),
            shortcut=shortcuts(rows),
        ),
    )


if __name__ == "__main__":
    main()
