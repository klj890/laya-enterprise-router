"""Recount paired and execution endpoints and calibration independently from raw files."""

import math
from collections import defaultdict, Counter
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports/evidence/r52"
C = D / "cloud"
W = ROOT / "checkpoints/r47/work"
EX = ["retrieve", "direct", "live_tool", "clarify"]


def data(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def route(p):
    return np.column_stack((p[:, 0], p[:, 1] + p[:, 2], p[:, 3])).astype("float64")


def scaled(p, t):
    a = np.log(np.clip(p, 1.0e-30, None)) / t
    v = np.exp(a - a.max(axis=1)[:, None])
    return v / v.sum(axis=1)[:, None]


def calibration(arm, train):
    rs = [t for t in train if t["part"] != "fit"]
    gold = np.array([[0, 1, 1, 2][EX.index(r["execution"])] for r in rs])
    tix = np.array([r["part"] == "temp" for r in rs])
    count = Counter(t["rid"] for t in rs)
    wg = np.array([1 / count[r["rid"]] for r in rs])
    configs = data(C / (arm + "-fit.json"))["models"]
    with np.load(C / (arm + "-cal.npz"), allow_pickle=False) as cal:
        assert set(cal.files) == set(configs)
        for key, m in configs.items():
            assert m["rows"] == m["groups"] * 480
            assert m["steps"] == (240 if m["name"] != "ttt" else 0)
            p = route(cal[key])

            def loss(t):
                s = scaled(p[tix], t)
                return float(
                    np.average(
                        -np.log(np.clip(s[np.arange(len(s)), gold[tix]], 1e-30, 1)),
                        weights=wg[tix],
                    )
                )

            grid = {v / 10: loss(v / 10) for v in range(5, 51)}
            chosen = min(grid, key=grid.get)
            assert m["cal"]["T"] == chosen
            assert (
                max(abs(m["cal"]["loss"][str(v)] - z) for v, z in grid.items()) < 1e-5
            )
            q = scaled(p, chosen)
            scores = defaultdict(list)
            for i, r in enumerate(rs):
                if not tix[i]:
                    scores[r["component"]].append(1 - q[i, gold[i]])
            assert len(scores) == 40
            cutoff = sorted(max(values) for values in scores.values())[36]
            assert abs(m["cal"]["q"] - cutoff) < 1e-8
    return len(rs) * len(configs)


def unpack(raw):
    p = route(raw)
    pred = p.argmax(1)
    return np.select(
        (pred == 0, pred == 2, raw[:, 1] >= raw[:, 2]), (0, 3, 1), default=2
    )


def main():
    old = data(ROOT / "reports/evidence/r47/0.3.21.json")
    new = data(ROOT / "reports/evidence/r47/0.6.0.json")
    assert all(
        old[k] == new[k]
        for k in ("ids_sha", "truncated", "logits", "p", "actions", "correct")
    )
    assert len(old["actions"]) == 240
    lock = data(D / "lock.json")
    for k, v in lock["inputs"].items():
        assert sha(W / k) == v, k
    for name in (
        "r48_reader.py",
        "r49_heads.py",
        "r52_latency.py",
        "r48_assets.py",
        "r52_run.sh",
    ):
        assert sha(ROOT / "scripts" / name) == lock["inputs"][name]
    sums = {
        k: v
        for v, k in (x.split() for x in (C / "heads.sha256").read_text().splitlines())
    }
    assert sums["code.sha256"] == sha(W / "code.sha256")
    inputs = data(W / "train.json")
    groups = [
        set(r["component"] for r in inputs["train"] if r["part"] == n)
        for n in ["fit", "temp", "conf"]
    ]
    assert list(map(len, groups)) == [64, 24, 40] and len(set.union(*groups)) == 128
    total = cal = 0
    for arm in "BV":
        assert sums["evidence/" + arm + "-fit.json"] == sha(C / (arm + "-fit.json"))
        cal += calibration(arm, inputs["train"])
        for k in ["dev", "lang"]:
            with np.load(C / f"{arm}-{k}-p.npz", allow_pickle=False) as t:
                for v in t.values():
                    assert len(v) == len(inputs[k]) and np.isfinite(v).all()
                    total += len(v)
    docs = data(W / "confirm.json")
    counts = Counter()
    for s, rows in docs.items():
        gold = np.array([EX.index(r["execution"]) for r in rows])
        expected = data(D / (s + "-metrics.json"))["metrics"]
        ids = defaultdict(list)
        main_quads = defaultdict(list)
        for j, r in enumerate(rows):
            if r["kind"] == "quad" and r["primary"] and r["col"] != 2:
                main_quads[r["family"]].append(j)
            if r["kind"] == "system":
                ids[r["rid"]].append(j)
        assert len(main_quads) == 64 and all(len(g) == 2 for g in main_quads.values())
        assert len(ids) == 480
        for arm in "BV":
            with np.load(C / f"{arm}-{s}-p.npz", allow_pickle=False) as t:
                for k, raw in t.items():
                    assert (
                        np.isfinite(raw).all()
                        and raw.shape == (2176, 4)
                        and np.max(abs(raw.sum(1) - 1)) < 1e-5
                    )
                    hit = unpack(raw) == gold
                    total += len(raw)
                    assert (
                        sum(all(hit[g]) for g in main_quads.values())
                        == expected[k]["summary"]["both"]
                    )
                    for n in (1, 2, 4, 8):
                        wrong = Counter(
                            str(int((~hit[g]).sum()))
                            for g in ids.values()
                            if len(g) == n
                        )
                        assert dict(wrong) == expected[k]["w" + str(n)]["wrong"]
                    counts[k] += expected[k]["summary"]["both"]
    pair = data(D / "paired.json")["V42"]["both"]
    assert pair["B"] == counts["B-chain-8-42"] and pair["V"] == counts["V-chain-8-42"]
    assert pair["wins"] - pair["losses"] == pair["V"] - pair["B"]
    post = data(D / "posthoc.json")
    for n, entry in post["oracle"].items():
        assert len(entry["heads"]) == int(n)
        hits = defaultdict(list)
        missed = Counter()
        for s, rows in docs.items():
            predictions = []
            for key in entry["heads"]:
                with np.load(C / f"{key[0]}-{s}-p.npz", allow_pickle=False) as prob:
                    predictions.append(unpack(prob[key]))
            for i, r in enumerate(rows):
                if r["kind"] != "system" or r["width"] != 8:
                    continue
                ok = EX.index(r["execution"]) in {p[i] for p in predictions}
                hits[r["rid"]].append(ok)
                missed[r["factor"]] += int(not ok)
        assert len(hits) == 64 and all(len(v) == 8 for v in hits.values())
        assert sum(map(all, hits.values())) == entry["exact"]
        assert sum(map(sum, hits.values())) == entry["items"]
        assert missed == entry["missed"]
    sizes = Counter()
    for f in C.glob("timing-*.json"):
        z = data(f)
        assert len(z["warm"]) == 5
        for w in (1, 2, 4, 8):
            times = sorted(t["ms"] for t in z["hot"] if t["n"] == w)
            sizes[f.name] += len(times)
            ref = data(D / "latency.json")[z["path"]]["runs"][z["rep"]]["widths"][
                str(w)
            ]["ms"]
            assert [
                times[math.ceil(q * len(times)) - 1] for q in [0.5, 0.95, 0.99, 1]
            ] == ref
    assert len(sizes) == 9 and sum(sizes.values()) == 576
    out = dict(
        raw_predictions=total,
        calibration_predictions=cal,
        primary_counts=counts,
        traces=sizes,
        r47=240,
        groups=list(map(len, groups)),
        posthoc_ceilings=post["oracle"],
        files={p.name: sha(p) for p in sorted(C.iterdir()) if p.is_file()},
    )
    (D / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(total, cal, sum(sizes.values()), pair["B"], pair["V"])


if __name__ == "__main__":
    main()
