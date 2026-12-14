"""R139-140. Family-resampled evaluation of single decisions."""

from collections import Counter, defaultdict
import math
import numpy as np
from r133_input import D, MAIN, LABEL, verify, evaluation, sha, read, write


def metric(y, p):
    cm = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    n = len(p)

    def rat(a, b):
        return float(a / b) if b else None

    return dict(
        cm=cm.tolist(),
        n=n,
        accuracy=rat(cm.trace(), n),
        recall=rat(cm[0, 0], cm[0].sum()),
        fpr=rat(cm[1:, 0].sum(), cm[1:].sum()),
        clarify=rat(cm[2, 2], cm[2].sum()),
    )


def exact(w, loss):
    n = w + loss
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, loss) + 1)) / 2**n)


def bootstrap(rows, ix, y, a, b):
    rng = np.random.default_rng(142)
    strata = defaultdict(lambda: defaultdict(list))
    for i in ix:
        strata[rows[i]["domain"]][rows[i]["group"]].append(i)
    total = np.zeros((10000, 3))
    for groups in strata.values():
        ids = np.asarray(list(groups.values()))
        assert ids.ndim == 2
        ca = (y[ids] == a[ids]).sum(1)
        cb = (y[ids] == b[ids]).sum(1)
        pop = np.column_stack([ca, cb, ca - cb])
        count = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), size=10000)
        total += count @ pop
    w = int(np.sum((a[ix] == y[ix]) & (b[ix] != y[ix])))
    loss = int(np.sum((a[ix] != y[ix]) & (b[ix] == y[ix])))
    return dict(
        main_ci=np.quantile(total[:, 0] / len(ix), [0.025, 0.975]).tolist(),
        baseline_ci=np.quantile(total[:, 1] / len(ix), [0.025, 0.975]).tolist(),
        delta_ci=np.quantile(total[:, 2] / len(ix), [0.025, 0.975]).tolist(),
        wins=w,
        losses=loss,
        difference=(w - loss) / len(ix),
        exact_p=exact(w, loss) if len(ix) == 112 else None,
    )


def score():
    verify()
    info = read(D / "infer.json")
    assert info["sha"] == sha(D / "scores.npz") and info["fit"] == sha(D / "fit.json")
    rows = evaluation()
    with np.load(D / "scores.npz") as z:
        pred = {k: z[k].argmax(1) for k in z.files}
    y = np.array([LABEL.find(r["y"]) for r in rows])
    ix = defaultdict(list)
    for i, r in enumerate(rows):
        ix[r["source"]].append(i)
        if r["source"] == "single":
            for col in ["kind", "domain"]:
                ix[r[col]].append(i)
    result = {}
    for k, a in pred.items():
        record = {
            name: metric(y[ids], a[ids])
            for name, ids in ix.items()
            if name != "unclear" and max(ids) < len(a)
        }
        j = ix["history"]
        record["both"] = int((a[j] == y[j]).reshape(-1, 2).all(1).sum())
        record["same"] = int((a[j][::2] == a[j][1::2]).sum())
        record["unresolved"] = Counter(LABEL[a[i]] for i in ix["unclear"])
        n = int((a[ix["single"]] == y[ix["single"]]).sum())
        record["bounds"] = [n / 120, (n + 8) / 120]
        result[k] = record
    paired = {
        k: bootstrap(rows, ix[k], y, pred[MAIN], pred["R132"])
        for k in ("single", "history", "v2validation", "r132")
    }
    examples = []
    for i, r in enumerate(rows[:256]):
        examples.append(dict(**r, pred={k: LABEL[a[i]] for k, a in pred.items()}))
    return dict(arms=result, paired=paired), examples


if __name__ == "__main__":
    scores, examples = score()
    write(D / "metrics.json", scores)
    write(D / "examples.json", examples)
    print(scores["paired"])
    for k, a in scores["arms"].items():
        print(
            k,
            *[
                round(a[s]["accuracy"] * 100, 2)
                for s in ["single", "history", "v2validation", "r132"]
                if s in a
            ],
        )
