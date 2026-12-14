"""Post hoc minimal entity substitutions with both frozen systems."""

import json
import numpy as np
from difflib import SequenceMatcher
from r113_data import D, AUTH, verify, write, read, sha, ROOT, save
from r107_models import init, Reader, state
from r115_events import clean, evidence, build
from r116_encode import baseline
from r117_fit import matrix, predict, load_head
from r120_score import MAIN, BASE, decode


def items():
    for s in AUTH:
        for i, line in enumerate((D / (s + ".jsonl")).read_text().splitlines()):
            f = json.loads(line)
            a, b, q, g, o, rev, restore = f[1], f[2], f[3], f[7], f[8], f[13], f[14]
            rb = rev.replace(a, b)
            both = ([g, o] if i % 2 else [o, g]) + (
                [rev, rb] if i % 4 < 2 else [rb, rev]
            )
            yield dict(
                family=f"{s}{i:02}",
                shared=SequenceMatcher(None, a, b, autojunk=False)
                .find_longest_match()
                .size,
                q=q,
                h=[
                    "\n".join(h)
                    for h in [
                        [g, rev],
                        [g, rb],
                        both + [restore],
                        both + [restore.replace(a, b)],
                    ]
                ],
            )


def main():
    init()
    verify("eval")
    r = Reader("B", "mps")
    rows = list(items())
    pairs = [(h, v["q"]) for v in rows for h in v["h"]]
    x = np.repeat(
        np.concatenate(
            [
                r.encode([state([clean(j["q"], "scope")]) for j in rows[k : k + 16]])[0]
                for k in range(0, len(rows), 16)
            ]
        ),
        4,
        axis=0,
    )
    data = {k: build(pairs, k) for k in ["legacy", "event"]}
    data["p"] = baseline("R92", x, data["legacy"])
    pred = predict(load_head(MAIN, read(D / "fit.json")), *matrix(data, "event"))
    outputs = {BASE: data["p"], MAIN: pred}
    events = np.array([evidence(q, h)[1]["event"] for h, q in pairs]).reshape(-1, 4)
    shared = np.array([r["shared"] >= 3 for r in rows])
    metrics = {}
    for k, p in outputs.items():
        d = decode(p).reshape(-1, 4)
        with np.load(D / "scores.npz") as old:
            assert np.array_equal(d[:, 0], decode(old[k])[4:4176:29])
        for entry, y, scores in zip(rows, d, p.reshape(-1, 4, 4), strict=True):
            entry[k] = dict(y="".join(y), p=scores.tolist())
        metrics[k] = {}
        for j, (name, left, right) in enumerate(
            [("revoke", "R", "D"), ("restore", "D", "R")]
        ):
            i = 2 * j
            a, b = d[:, i], d[:, i + 1]
            good = (a == left) & (b == right)
            metrics[k][name] = {}
            for key, mask in [
                ("all", np.ones(144, bool)),
                ("similar", shared),
                ("distinct", ~shared),
            ]:
                metrics[k][name][key] = dict(
                    n=int(mask.sum()),
                    correct_a=int((mask & (a == left)).sum()),
                    correct_b=int((mask & (b == right)).sum()),
                    both=int((mask & good).sum()),
                    same=int((mask & (a == b)).sum()),
                    same_event=int((mask & (events[:, i] == events[:, i + 1])).sum()),
                )
    for v, e in zip(rows, events, strict=True):
        v["events"] = e.tolist()
    save(D / "target.gz", rows)
    write(
        D / "target.json",
        dict(
            plan=sha(ROOT / "docs/plans/r120-target.md"),
            payload=sha(D / "target.gz"),
            metrics=metrics,
        ),
    )


if __name__ == "__main__":
    main()
