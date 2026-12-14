"""Fixed-head history ablation on the new inputs only."""

import numpy as np
from r133_input import D, MAIN, LABEL, evaluation, read, write, verify, sha
from r139_score import metric, bootstrap


def replay(raw):
    rows = evaluation()[:184]
    y = np.array([LABEL.find(r["y"]) for r in rows])
    ix = list(range(120, 184))
    assert sha(D / "scores.npz") == read(D / "infer.json")["sha"]
    result = {}
    with np.load(D / "scores.npz") as f:
        for k in (MAIN, "equal-q"):
            p = np.array(raw[k])
            assert p.shape == (2, 184)
            assert np.array_equal(p[0, :120], p[1, :120])
            assert np.array_equal(p[int(k == MAIN)], f[k][:184].argmax(1))
            result[k] = dict(
                query=metric(y[ix], p[0, ix]),
                full=metric(y[ix], p[1, ix]),
                paired=bootstrap(rows, ix, y, p[1], p[0]),
            )
    return result


def run():
    from r138_eval import init, Reader, heads, single

    verify()
    init()
    reader = Reader("B", "mps")
    states = [r["state"] for r in evaluation()[:184]]
    hs, _ = heads()
    raw = {}
    for k in (MAIN, "equal-q"):
        raw[k] = []
        for a in ([s[-1:] for s in states], states):
            raw[k].append(
                np.concatenate(
                    [
                        single(reader, hs[k], a[j : j + 16]).argmax(1)
                        for j in range(0, len(a), 16)
                    ]
                ).tolist()
            )
    d = replay(raw)
    write(D / "history-check.json", dict(raw=raw, metrics=d))
    print(d)


if __name__ == "__main__":
    run()
