"""Historical symptoms and segment recall on already opened R52 development inputs."""

import numpy as np
from r54_panel import EV, D, W, read, write, group, locate, rank
from r52_evaluate import labels
from r52_audit import unpack


def main():
    result = {}
    data = read(W / "confirm.json")
    for s, rows in data.items():
        by_key = {
            (r["family"], r["q"]): i
            for i, r in enumerate(rows)
            if r["kind"] == "system" and r["width"] == 1
        }
        eight = [
            i for i, r in enumerate(rows) if r["kind"] == "system" and r["width"] == 8
        ]
        subset = [rows[i] for i in eight]
        one = [by_key[r["family"], r["q"]] for r in subset]
        for r, j in zip(subset, one, strict=True):
            h = rows[j]["h"]
            r["assigned"] = [[r["h"].splitlines().index(h)] if h else []]
        gold = labels(rows)[0]
        assert np.array_equal(gold[one], gold[eight])
        result[s] = dict(location=locate(subset))
        for a in "BV":
            with np.load(EV / "r52/cloud" / (a + "-" + s + "-p.npz")) as src:
                hit = unpack(src[a + "-chain-8-42"]) == gold
            loc = {}
            for i, r in enumerate(subset):
                if r["factor"] == "valid":
                    ranked = rank(r["q"], r["h"])
                    found = ranked[0][0] > 0 and ranked[0][1] == r["assigned"][0][0]
                    loc[r["family"]] = [bool(found), bool(hit[eight[i]])]
            result[s][a] = dict(
                located_and_correct=sum(x and y for x, y in loc.values()),
                by_factor={
                    f: [
                        int(hit[[one[i] for i in ids]].sum()),
                        int(hit[[eight[i] for i in ids]].sum()),
                    ]
                    for f, ids in group(
                        range(len(subset)), lambda i: subset[i]["factor"]
                    ).items()
                },
            )
    for a in "BV":
        for f, v in read(EV / "r52/posthoc.json")["width_change"][
            a + "-chain-8-42"
        ].items():
            assert [
                sum(result[s][a]["by_factor"][f][i] for s in data) for i in [0, 1]
            ] == [v["single"], v["eight"]]
    write(D / "historical.json", result)
    print(
        [
            (
                s,
                d["location"]["valid"],
                d["B"]["located_and_correct"],
                d["V"]["located_and_correct"],
            )
            for s, d in result.items()
        ]
    )


if __name__ == "__main__":
    main()
