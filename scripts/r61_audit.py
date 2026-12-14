"""Independent count and exact test reconstruction from frozen four-way scores."""

import math
from collections import defaultdict, Counter
import random
import numpy as np
from r54_panel import D, ROOT, inputs, load_source, read, write, sha, SOURCES

LABELS = ["retrieve", "direct", "live_tool", "clarify"]


def decide(p):
    assert p.ndim == 2 and p.shape[1] == 4 and np.isfinite(p).all() and (p >= 0).all()
    assert np.max(abs(p.sum(1) - 1)) < 1e-5
    x, y, z, w = p.T
    skip = y + z
    return np.where(
        (x >= skip) & (x >= w), 0, np.where(w > skip, 3, np.where(y >= z, 1, 2))
    )


def index_check(data):
    meta = read(D / "index-meta.json")
    assert meta["plan"] == sha(ROOT / "docs/plans/r61-index-audit.md")
    assert meta["code"] == sha(ROOT / "scripts/r61_index.py")
    counts = read(D / "index.json")["heads"]
    by_source = {}
    all_rows = data["Coast"] + data["Peak"]
    selected = [
        r
        for r in all_rows
        if r["kind"] == "system" and r["width"] == 8 and r["factor"] == "valid"
    ]
    assert len(selected) == 96
    for r in selected:
        g = {
            x["kind"]: x
            for x in all_rows
            if x["family"] == r["family"] and x["kind"] in ("near", "neutral", "delete")
        }
        assert len(g["near"]["h"]) == len(g["neutral"]["h"])
        for tag in ("near", "neutral"):
            text, note = g[tag]["h"].rsplit("\n", 1)
            assert text == r["h"] and note.endswith("不含条款。")
    with np.load(D / "index-p.npz", allow_pickle=False) as f:
        assert len(f.files) == 72
        for key, arms in counts.items():
            for variant, r in arms.items():
                suf = "" if variant == "original" else variant
                full = decide(f[(suf[1:] or "full") + ":" + key])
                cut = decide(f["delete" + suf + ":" + key])
                skip = (cut == 1) | (cut == 2)
                assert len(cut) == len(full) == 96
                assert (
                    r["both"],
                    r["direct"],
                    r["wrong_skip"],
                    r["wrong_direct"],
                    r["retrieve"],
                ) == (
                    sum((full == 1) & (cut == 0)),
                    sum(full == 1),
                    sum(skip),
                    sum(cut == 1),
                    sum(cut == 0),
                )
                if key == "plus-8-42":
                    by_source[variant] = {
                        s: int(
                            sum(
                                skip[i]
                                for i, row in enumerate(selected)
                                if row["family"].startswith(s + "-")
                            )
                        )
                        for s in SOURCES
                    }
    return by_source


def main():
    for doc in (read(D / "design.json"), read(D / "lock.json")["files"]):
        for key, val in doc.items():
            assert sha(ROOT / key) == val, key
    data = inputs()
    for s in SOURCES:
        assert data[s] == load_source(s)[0]
    a = read(D / "metrics.json")
    hist = defaultdict(Counter)
    passed = defaultdict(set)
    total = 0
    packet = []
    for s, rows in data.items():
        refs = np.array([LABELS.index(r["execution"]) for r in rows])
        ids = defaultdict(dict)
        req = defaultdict(list)
        weights = Counter()
        for j, r in enumerate(rows):
            if r["kind"] == "system":
                req[r["rid"]].append(j)
            if r["kind"] == "delete" or (
                r["kind"] == "system" and r["factor"] == "valid" and r["width"] == 8
            ):
                ids[r["family"]][r["kind"]] = j
                if s in SOURCES:
                    packet.append(r["family"])
            weights[r["kind"]] += 1
        path = D / (s + "-p.npz")
        assert sha(path) == read(D / "inference.json")["hashes"][s]
        with np.load(path, allow_pickle=False) as f:
            for key, p in f.items():
                hit = decide(p) == refs
                total += len(hit)
                if s not in SOURCES:
                    continue
                assert len(ids) == 48 and len(req) == 720 and len(f.files) == 44
                for fam, ix in ids.items():
                    if hit[ix["system"]] and hit[ix["delete"]]:
                        passed[key].add(fam)
                for g in req.values():
                    n = len(g)
                    hist[key][n, "items"] += int(hit[g].sum())
                    hist[key][n, "exact"] += int(all(hit[g]))
    for key, r in a.items():
        assert len(passed[key]) == r["primary"]
        for n in (1, 2, 4, 8):
            for m in ("items", "exact"):
                assert hist[key][n, m] == r["w"][str(n)][m]
    b = passed["B-42"]
    v = passed["plus-8-42"]
    wins = len(v - b)
    losses = len(b - v)
    n = wins + losses
    p = min(
        1,
        sum(
            math.comb(n, i)
            for i in range(n + 1)
            if i <= min(wins, losses) or i >= max(wins, losses)
        )
        / 2**n,
    )
    main = read(D / "pairs.json")["plus-8-42"]["primary"]
    assert (wins, losses, p) == (main["wins"], main["losses"], main["p"])
    random.Random(5408).shuffle(packet)
    # Explicitly exploratory sensitivity, never dropping rows from the main analysis.
    flagged = sorted({packet[i] for i in (37, 90, 115, 124, 160)})
    flagged_result = dict(
        families=flagged,
        n=96 - len(flagged),
        B=len(b.difference(flagged)),
        candidate=len(v.difference(flagged)),
    )
    timing = read(D / "timing.json")
    lat = read(D / "latency.json")
    assert len(timing["trials"]) == 9
    for t in timing["trials"]:
        assert len(t["warm"]) == 5 and len({r["id"] for r in t["hot"]}) == 64
        for w in (1, 2, 4, 8):
            times = sorted(r["ms"] for r in t["hot"] if r["n"] == w)
            assert (
                len(times) == 16
                and [times[7], times[15], times[15]]
                == lat[t["path"]][t["rep"]]["widths"][str(w)]["quantiles"]
            )
    out = dict(
        index_predictions=72 * 96,
        index_skip=index_check(data),
        predictions=total,
        baseline=len(b),
        candidate=len(v),
        wins=wins,
        losses=losses,
        p=p,
        sensitivity=flagged_result,
        hot=576,
        warm=45,
    )
    write(D / "audit.json", out)
    print(out)


if __name__ == "__main__":
    main()
