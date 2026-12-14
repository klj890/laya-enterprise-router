"""Post-hoc feasibility only; no thresholds exported."""

import numpy as np
from r133_input import D, MAIN, read, sha, write, evaluation


def limits(scores, y):
    m = scores[:, 0] - scores[:, 1:].max(1)
    pos = np.sort(m[y])[::-1]
    neg = np.sort(m[~y])[::-1]
    n = len(pos)
    k = len(neg)
    required = (95 * n + 99) // 100
    allowed = k // 10
    return dict(
        positives=n,
        negatives=k,
        required=required,
        allowed=allowed,
        min_fp=int((neg >= pos[required - 1]).sum()),
        max_tp=int((pos > neg[allowed]).sum()),
    )


def diagnose():
    assert sha(D / "scores.npz") == read(D / "infer.json")["sha"]
    rows = evaluation()
    result = {}
    with np.load(D / "scores.npz") as bank:
        for src in ("single", "history", "v2validation", "r132"):
            ids = [i for i, r in enumerate(rows) if r["source"] == src]
            y = np.array([rows[i]["y"] == "R" for i in ids])
            result[src] = {
                k: limits(bank[k][ids], y)
                for k in (MAIN, "R132", "v2-full", "pool-full", "v3-full")
            }
    with np.load(D / "oof.npz") as f:
        correct = f["scores"].argmax(1) == f["y"]
        result["train_oof_correct"] = [
            int(correct[:300].sum()),
            int(correct[300:].sum()),
        ]
    return result


if __name__ == "__main__":
    d = diagnose()
    print({k: v[MAIN] for k, v in d.items() if k != "train_oof_correct"})
    write(D / "ranking.json", d)
