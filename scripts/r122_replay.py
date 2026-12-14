"""Rebuild all decision counts from stored probability arrays, without checkpoints."""

import statistics
from collections import Counter
import numpy as np
from r113_data import D, get, read, write, sha, AUTH, blind


def action(row):
    a, b, c, d = row
    r = [a, np.float32(b + c), d]
    return ("R", "D" if b >= c else "T", "C")[r.index(max(r))]


def main():
    rows = get(D / "panel.gz")
    old = get(D / "old.gz")
    results = read(D / "paired.json")
    assert results["lock"] == sha(D / "lock.json")
    for j, s in enumerate(AUTH):
        trial = [r for r in blind(rows) if r["author"] == AUTH[(j + 1) % 3]]
        assert (
            "".join(v["y"] for v in trial) == read(D / (s + ".review.json"))["labels"]
        )
    baseline = {}
    errors = {}
    with np.load(D / "scores.npz") as f:
        for k in f.files:
            p = f[k]
            assert (
                p.shape == (5664, 4)
                and np.isfinite(p).all()
                and np.allclose(p.sum(1), 1)
            )
            acts = [action(v) for v in p]
            gold = results["scores"][k]
            new = {r["id"]: a for r, a in zip(rows, acts[:4176], strict=True)}
            baseline[k] = new
            success = {r["id"]: new[r["id"]] == r["y"] for r in rows}
            assert sum(success.values()) == gold["n"]
            assert (
                sum(
                    a == "T" and r["y"] != "T"
                    for r, a in zip(rows, acts[:4176], strict=True)
                )
                == gold["false_tool"]
            )
            for j, tags in [
                ("material", "good other field"),
                ("reference", "none one both pick"),
                ("validity", "good revoke restore"),
            ]:
                n = sum(
                    all(success[r["family"] + "/" + tag] for tag in tags.split())
                    for r in rows[::29]
                )
                assert n == gold["groups"][j]
            assert (
                abs(
                    gold["primary"]
                    - sum(
                        gold["groups"][j] for j in ["material", "reference", "validity"]
                    )
                    / 432
                )
                < 1e-12
            )
            ok = [r["y"] == v for r, v in zip(old, acts[4176:], strict=True)]
            assert sum(ok[:720]) == gold["old"] and sum(ok[720:]) == gold["eight"]
            if k in ("R92", "event-direction-42"):
                errors[k] = [r["id"] for r in rows if not success[r["id"]]]
    times = read(D / "timing.json")["trials"]
    latency = read(D / "latency.json")
    for arm, v in latency.items():
        key = arm if arm == "R92" else arm + "-direction-42"
        trials = [t for t in times if t["arm"] == arm]
        assert len(trials) == 3
        assert all(
            Counter(x["id"] for x in t["hot"])
            == Counter(r["id"] for r in read(D / "timed.json"))
            for t in trials
        )
        for n in [1, 2, 4, 8]:
            a = [x for t in trials for x in t["hot"] if x["n"] == n]
            if n == 1:
                assert all(x["y"] == baseline[key][x["id"]] for x in a)
            ms = [x["ms"] for x in a]
            assert (
                abs(
                    statistics.quantiles(ms, n=100, method="inclusive")[94]
                    - v[str(n)]["ms"][1]
                )
                < 1e-9
            )
    target = get(D / "target.gz")
    for k in errors:
        codes = ["".join(action(a) for a in r[k]["p"]) for r in target]
        assert all(
            y[0] == baseline[k][r["family"] + "/revoke"] and y == r[k]["y"]
            for r, y in zip(target, codes, strict=True)
        )
        for i, name, pair in [(0, "revoke", "RD"), (2, "restore", "DR")]:
            assert (
                sum(y[i : i + 2] == pair for y in codes)
                == read(D / "target.json")["metrics"][k][name]["all"]["both"]
            )
    diff = [
        (v, w)
        for v, w in zip(
            results["scores"]["R92"]["family"],
            results["scores"]["event-direction-42"]["family"],
            strict=True,
        )
    ]
    assert (
        abs(statistics.mean(w - v for v, w in diff) - results["stats"]["delta"]) < 1e-12
    )
    write(
        D / "replay.json",
        dict(
            verified_predictions=37 * 5664,
            hot=15 * 192,
            blind=384,
            extra=144 * 4 * 2,
            errors=errors,
        ),
    )


if __name__ == "__main__":
    main()
