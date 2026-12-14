"""Supplemental blinded AI label audit, never used for fitting or selection."""

from r52_evaluate import W, D, group, read, write
import sys
import random
import json
from collections import Counter


def main():
    samples = []
    for rows in read(W / "confirm.json").values():
        for uid, g in group(rows, lambda r: r["rid"]).items():
            k = g[0]["kind"]
            if (
                (k == "quad" and g[0]["primary"] and g[0]["col"] < 2)
                or (k == "system" and len(g) == 8)
                or k == "recover"
            ):
                samples.append((uid, g))
    random.Random(5213).shuffle(samples)
    blind = [[i, g[0]["h"], [r["q"] for r in g]] for i, (_, g) in enumerate(samples)]
    path = W / "blind52.jsonl"
    if sys.argv[1] == "pack":
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in blind)
        )
        print(len(samples), sum(len(g) for _, g in samples))
        return
    assert [json.loads(v) for v in path.read_text().splitlines()] == blind
    labels = read(D / "second.json")
    assert len(samples) == len(labels)
    counts = Counter()
    errors = []
    for i, (uid, g) in enumerate(samples):
        for ch, r in zip(labels[str(i)], g, strict=True):
            a = dict(
                R="retrieve", D="direct", T="live_tool", C="clarify", U="uncertain"
            )[ch]
            counts[r["execution"] + ">" + a] += 1
            if r["execution"] != a:
                errors.append([r["id"], r["execution"], a])
    write(
        D / "review.json",
        dict(confusion=counts, n=sum(counts.values()), disagreements=errors),
    )
    print(counts, len(errors))


if __name__ == "__main__":
    main()
