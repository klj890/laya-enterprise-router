"""Independent score reconstruction without model, fitting or statistical helpers."""

from collections import Counter
import statistics
import numpy as np
from r103_unified import ARMS, D, HEADS, read, write, load, sha, ORDER
from r65_signals import signals
from r77_binding import signals as binding
from r87_features import features


def lexical(k, q, h):
    if k == "R62":
        return signals(q, h, "full")
    if k == "R72":
        return signals(q, h, "new")
    if k == "R82":
        return binding(q, h, "inter-bind")
    return features(q, h, "scope")


def recover(k, p):
    if k not in HEADS:
        return "RSC"[max(range(3), key=p.__getitem__)]
    r, d, t, c = p
    vals = [r, np.float32(d + t), c]
    j = vals.index(max(vals))
    return ("R", "D" if d >= t else "T", "C")[j]


def audit():
    from verify_unified_cycle import score_inputs

    score_inputs()
    rows = load()
    summary = read(D / "paired.json")
    latency = read(D / "latency.json")
    out = {}
    time = read(D / "timing.json")
    test = {r["id"]: r["n"] for r in read(D / "timed.json")}
    for k in ARMS:
        record = read(D / (k + ".json"))
        y = np.load(D / (k + ".npy"), allow_pickle=False)
        assert y.shape == (1104, 4 if k in HEADS else 3)
        assert np.isfinite(y).all()
        pred = "".join(recover(k, p) for p in y)
        assert pred == record["pred"]
        details = summary["results"][k]
        cm = Counter()
        hit = Counter()
        full = 0
        mistakes = []
        for r, a in zip(rows, pred, strict=True):
            b = r["y"]
            true = "S" if b in ("D", "T") else b
            got = "S" if a in ("D", "T") else a
            if true == got:
                hit[r["kind"]] += 1
            if ORDER.index(r["kind"]) < 15:
                cm[true, got] += 1
                full += a == b
                if true != got:
                    mistakes.append(r["id"])
        assert details["cm"] == [[cm[b, a] for a in "RSC"] for b in "RSC"]
        assert details["micro"] == 720 - len(mistakes)
        assert (
            abs(
                details["ba"]
                - statistics.mean(
                    [cm["R", "R"] / 336, cm["S", "S"] / 240, cm["C", "C"] / 144]
                )
            )
            < 1e-12
        )
        assert all(hit[tag] == details["states"][tag] for tag in ORDER)
        if k in HEADS:
            assert full == details["four"]
        if k == "run3":
            assert record["default"] == pred.replace("S", "R")
        blocks = [t["hot"] for t in time["trials"] if t["k"] == k]
        assert all(
            {v["id"]: v["n"] for v in trial} == test and len(trial) == 144
            for trial in blocks
        )
        for n in (1, 2, 4, 8):
            ms = [v["ms"] for b in blocks for v in b if v["n"] == n]
            base = latency[k][str(n)]
            assert min(ms) > 0 and abs(statistics.median(ms) - base["ms"][0]) < 1e-9
            assert (
                abs(
                    statistics.quantiles(ms, n=100, method="inclusive")[94]
                    - base["ms"][1]
                )
                < 1e-9
            )
        out[k] = dict(raw_correct=details["micro"], errors=mistakes)
        if k in HEADS:
            blocks = {}
            for a, b in [
                ("valid", "revoke"),
                ("revoke", "restore"),
                ("two", "pick"),
                ("pick", "unpick"),
                ("unpick", "repick"),
                ("valid", "wrong"),
                ("none", "one"),
            ]:
                collisions = []
                for i in range(0, len(rows), 23):
                    lft, rgt = i + ORDER.index(a), i + ORDER.index(b)
                    left, right = rows[lft], rows[rgt]
                    assert left["q"] == right["q"] and left["y"] != right["y"]
                    if np.array_equal(
                        *[
                            np.asarray(lexical(k, v["q"], v["h"]), np.float32)
                            for v in (left, right)
                        ]
                    ):
                        assert pred[lft] == pred[rgt]
                        collisions.append(left["family"])
                blocks[a + "-" + b] = collisions
            out[k]["collisions"] = blocks
    write(
        D / "replay.json",
        dict(
            rows=len(rows),
            arms=out,
            comparisons=len(summary["pairs"]),
            timed=24 * 144,
            lock=sha(D / "lock.json"),
        ),
    )


if __name__ == "__main__":
    audit()
