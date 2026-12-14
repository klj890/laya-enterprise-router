"""Independent scalar replay, without checkpoints or training scripts."""

from collections import Counter
import statistics
import numpy as np
from r123_panel import D, MAIN, BASE, AUTH, read, write, sha, get, norm, blind


def action(p):
    r, d, t, c = p
    scores = [r, np.float32(d + t), c]
    return ("R", "D" if d >= t else "T", "C")[scores.index(max(scores))]


def main():
    rows = get(D / "panel.gz")
    res = read(D / "paired.json")
    traces = get(D / "trace.gz")
    verify = {}
    summaries = {}
    keys = [BASE, MAIN, "joint-ce-42"]
    for j, s in enumerate(AUTH):
        assert (
            "".join(r["y"] for r in blind(rows[:6912], j))
            == read(D / (s + ".review.json"))["labels"]
        )
    with np.load(D / "scores.npz") as z:
        for k in z.files:
            a = z[k]
            assert (
                a.shape == (15744, 4)
                and np.isfinite(a).all()
                and np.allclose(a.sum(1), 1)
            )
            codes = "".join(action(v) for v in a)
            ok = [r["y"] == y for r, y in zip(rows, codes, strict=True)]
            x = res["scores"][k]
            assert (
                x["hit"] == sum(ok[:6912])
                and x["r122"] == sum(ok[9504:13680])
                and x["r112"] == sum(ok[13680:14400])
            )
            assert x["tool"] == sum(
                r["y"] != "T" and y == "T"
                for r, y in zip(rows[:6912], codes[:6912], strict=True)
            )
            total = [
                int(ok[i] and ok[i + 1]) + int(ok[i + 2] and ok[i + 3])
                for i in range(0, 6912, 32)
            ]
            assert abs(sum(total) / 432 - x["main"]) < 1e-10
            for tag, start, end in [("old8", 14400, 15168), ("multi", 7776, 9504)]:
                failed = Counter(
                    rows[i]["family"] for i in range(start, end) if not ok[i]
                )
                assert [(sum(ok[start:end])), (end - start) // 8 - len(failed)] == x[
                    tag
                ]
            if k in keys:
                verify[k] = codes
                slot = {}
                for j in range(7776, 9504):
                    r = rows[j]
                    slot.setdefault(r["y"], []).append(ok[j])
                summaries[k] = dict(
                    multi_by_class={y: [sum(v), len(v)] for y, v in slot.items()},
                    old_states={
                        r["tag"]: sum(
                            ok[j]
                            for j in range(9504, 13680)
                            if rows[j]["tag"] == r["tag"]
                        )
                        for r in rows[9504:9533]
                    },
                    main_errors=[
                        rows[i]["id"] for i in range(6912) if not ok[i] and i % 32 < 4
                    ],
                )
    extra = read(D / "source.json")
    with np.load(D / "source.npz") as source:
        for k in source.files:
            seq = "".join(action(v) for v in source[k])
            assert len(seq) == 648
            assert extra["groups"][k]["correct"] == [
                seq[i::3].count(c) for i, c in enumerate("RCD")
            ]
            assert (
                sum(seq[j : j + 2] == "RC" for j in range(0, 648, 3))
                == extra["groups"][k]["both"]
            )
            assert (
                sum(seq[j] == seq[j + 1] for j in range(0, 648, 3))
                == extra["groups"][k]["unchanged"]
            )
    stages = [
        "original",
        "prefix_removed",
        "swap_evidence",
        "implicit_field",
        "use_alias",
    ]
    with np.load(D / "sensitivity.npz") as z:
        for k in keys:
            for i, m in enumerate(stages):
                y = "".join(action(p) for p in z[k][864 * i : 864 * (i + 1)])
                ref = "".join(verify[k][j : j + 4] for j in range(0, 6912, 32))
                if i == 0:
                    assert ref == y
                summary = read(D / "sensitivity.json")["results"][k][m]
                assert summary["withdraw"] == sum(
                    y[j : j + 2] == "RD" for j in range(0, 864, 4)
                )
                assert summary["restore"] == sum(
                    y[j + 2 : j + 4] == "DR" for j in range(0, 864, 4)
                )
                assert summary["changed"] == sum(
                    i != j for i, j in zip(ref, y, strict=True)
                )
    calls = read(D / "timing.json")["trials"]
    for k, v in read(D / "latency.json").items():
        data = [t for t in calls if t["arm"] == k]
        assert len(data) == 3
        for trial in data:
            assert Counter(x["id"] for x in trial["hot"]) == Counter(
                r["id"] for r in read(D / "timed.json")
            )
        for tag in ["single1", "old2", "old4", "old8", "new8"]:
            ms = [
                r["ms"]
                for trial in data
                for r in trial["hot"]
                if r["source"] + str(r["n"]) == tag
            ]
            assert (
                abs(
                    statistics.quantiles(ms, n=100, method="inclusive")[94]
                    - v[tag]["ms"][1]
                )
                < 1e-9
            )
    # Identification of the two unlabelled text spans is assessed after prediction.
    segments = Counter()
    for i in range(0, 6912, 32):
        a = norm(rows[i]["a"])
        f = norm(rows[i]["f"])
        p = traces[i][0]
        if not p:
            segments["inactive"] += 1
        elif p[1:] == [a, f]:
            segments["exact"] += 1
        elif p[1:] == [f, a]:
            segments["reversed"] += 1
        else:
            segments["partial_or_other"] += 1
    write(
        D / "replay.json",
        dict(
            lock=sha(D / "lock.json"),
            actions=314880,
            extra=12960,
            source_actions=2592,
            hot=2808,
            segments=segments,
            summaries=summaries,
        ),
    )


if __name__ == "__main__":
    main()
