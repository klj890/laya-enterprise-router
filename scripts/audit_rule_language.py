"""Post-lock supplemental replay of the pre-existing R29 development probes."""

import torch
from r41_cases import EV, save, sha, digest, require, group, SEEDS, route
from weight_language import CASES, TEXT, language, KINDS
from r32_vectors import model
from r34_benchmark import states, encode
from r43_heads import restore, predict, make_x, act
from r46_lock import verify


def main():
    verify()
    dest = EV / "r46/language-replay.json"
    require(sha(CASES) == TEXT and not dest.exists(), "drift or exists")
    rows = language()
    keys = sorted(
        {k for r in rows for k in [(r["q"],), (r["h"],), (r["h"], r["q"])] if k[0]}
    )
    agent = model()
    agent.model.encoder.eval()
    vs = {}
    logs = []
    for i in range(0, len(keys), 16):
        sub = keys[i : i + 16]
        vs.update(zip(sub, encode(agent, [states(*k) for k in sub], logs), strict=True))
    x = make_x(rows, vs, [r["h"] for r in rows])
    output = {}
    for z in SEEDS:
        for arm in ("A", "M"):
            k = arm + str(z)
            p = predict(restore(k), x)
            pred = [route(act(t)) for t in p]
            hit = [a == r["action"] for a, r in zip(pred, rows, strict=True)]
            stats = {
                kind: sum(hit[i] for i, r in enumerate(rows) if r["kind"] == kind)
                for kind in KINDS
            }
            by = group(range(len(rows)), lambda i: rows[i]["family"])
            pairs = {}
            for a, b in [
                ("clean", "typo"),
                ("clean", "mixed"),
                ("clean", "mixed_typo"),
                ("missing", "restored"),
                ("mixed", "mixed_missing"),
            ]:
                ids = [{rows[i]["kind"]: i for i in g} for g in by.values()]
                pairs[a + "-" + b] = dict(
                    both=sum(hit[t[a]] and hit[t[b]] for t in ids),
                    switch=sum(pred[t[a]] != pred[t[b]] for t in ids),
                    n=len(ids),
                )
            output[k] = dict(accuracy_counts=stats, pairs=pairs, raw=p.tolist())
            print(k, stats)
    save(
        dest,
        dict(
            code=sha(__file__),
            source=TEXT,
            rows=digest(rows),
            logs=logs,
            device="MPS FP32",
            results=output,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
