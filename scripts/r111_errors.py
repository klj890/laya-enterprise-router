"""Descriptive error overlaps after unblinding. No fusion or model selection."""

from collections import Counter
from itertools import combinations
from r103_unified import (
    D,
    ARMS,
    PRIMARY,
    ORDER,
    HEADS,
    read,
    write,
    load,
    route,
    sha,
)


def main():
    from verify_unified_cycle import score_inputs

    score_inputs()
    rows = load()
    preds = {k: read(D / (k + ".json"))["pred"] for k in ARMS}
    out = {}
    for name, arms, conv in [("three", ARMS, route), ("four", list(HEADS), str)]:
        hit = {
            k: {
                r["id"]
                for r, a in zip(rows, preds[k], strict=True)
                if conv(r["y"]) == conv(a)
            }
            for k in arms
        }
        main = {r["id"] for r in rows if r["kind"] in PRIMARY}
        missed = {r["id"] for r in rows} - set.union(*hit.values())
        transitions = {}
        for a, b in combinations(arms, 2):
            win = (hit[b] - hit[a]) & main
            loss = (hit[a] - hit[b]) & main
            transitions[a + "-" + b] = dict(
                gain=len(win),
                loss=len(loss),
                by_state={
                    j: [sum(x.endswith("/" + j) for x in v) for v in (win, loss)]
                    for j in PRIMARY
                },
            )
        out[name] = dict(
            common_misses=sorted(missed),
            main_common_misses=len(main & missed),
            all_correct=len(main & set.intersection(*hit.values())),
            transitions=transitions,
            per_state=Counter(j for j in ORDER for x in missed if x.endswith("/" + j)),
        )
    write(D / "overlap.json", dict(lock=sha(D / "lock.json"), **out))


if __name__ == "__main__":
    main()
