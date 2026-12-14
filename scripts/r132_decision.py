"""Original single-route view. No fitting, no reinterpretation as live execution."""

from collections import Counter, defaultdict
import numpy as np
from r123_panel import D, PREV, ROOT, read, write, get
from r103_unified import route
from r120_score import decode


def summarize(rows, acts):
    actual = [route(r["y"]) for r in rows]
    decisions = [route(v) for v in acts]
    pairs = Counter(zip(actual, decisions, strict=True))
    cm = [[pairs[y, p] for p in "RSC"] for y in "RSC"]

    def ratio(n, d):
        return [n, d, n / d if d else None]

    n = len(rows)
    r, s, c = map(sum, cm)
    return dict(
        cm=cm,
        accuracy=ratio(cm[0][0] + cm[1][1] + cm[2][2], n),
        retrieve=ratio(cm[0][0], r),
        false_rag=ratio(cm[1][0] + cm[2][0], s + c),
        skip=ratio(cm[1][1], s),
        clarify=ratio(cm[2][2], c),
        skip_to_rag=ratio(cm[1][0], s),
        binary=ratio(cm[0][0] + s + c - cm[1][0] - cm[2][0], n),
    )


def main():
    allrows = get(D / "panel.gz")
    sets = {
        "all": range(6912),
        "no_ambiguous": [i for i in range(6912) if i % 32 != 26],
        "only_question": [i for i in range(6912) if not allrows[i]["h"]],
        "R122": range(9504, 13680),
        "R112": range(13680, 14400),
    }
    result = {}
    with np.load(D / "scores.npz", allow_pickle=False) as f:
        for k in f.files:
            a = decode(f[k])
            result[k] = {}
            for s, ix in sets.items():
                rows = [allrows[i] for i in ix]
                pred = [a[i] for i in ix]
                result[k][s] = summarize(rows, pred)
                if s == "no_ambiguous":
                    result[k]["skip_blocked"] = summarize(
                        rows, ["R" if j in "DT" else j for j in pred]
                    )
    run3 = read(PREV.parent / "r112/run3.json")
    rows = allrows[13680:14400]
    for name in ("pred", "default"):
        result["run3_" + name] = {
            "R112": summarize(
                rows, [a for i, a in enumerate(run3[name]) if i % 23 < 15]
            )
        }
    grouped = defaultdict(Counter)
    for i in sets["no_ambiguous"]:
        r = allrows[i]
        grouped[r["q"]][route(r["y"])] += 1
    assert not read(ROOT / "checkpoints/run-3/policy.json")["enabled"]
    write(
        D / "decision.json",
        dict(
            raw=result,
            unique_questions=len(grouped),
            conflicting=sum(len(c) > 1 for c in grouped.values()),
            q_only_upper=sum(max(c.values()) for c in grouped.values()),
        ),
    )


if __name__ == "__main__":
    main()
