"""Post hoc non-ranking interventions under fixed weights."""

import numpy as np
from r123_panel import ROOT, D, BASE, MAIN, read, write, sha, verify, get, save
from r126_models import (
    init,
    prior,
    Reader,
    state,
    prior_predict,
    compute,
    apply,
    weight,
    clean,
)
from r120_score import decode
from r130_score import endpoints

MODES = ["original", "prefix_removed", "swap_evidence", "implicit_field", "use_alias"]


def variant(r, mode):
    q, h = r["q"], r["h"].splitlines()
    assert q.startswith("请帮我确认，")
    if mode == "prefix_removed":
        q = q.removeprefix("请帮我确认，")
    if mode == "swap_evidence":
        h[:2] = h[:2][::-1]
    if mode == "implicit_field":
        h[2:] = [s.replace(r["f"], "上述项目") for s in h[2:]]
    if mode == "use_alias":
        h[2:] = [s.replace(r["a"], r["alias"]) for s in h[2:]]
        h.insert(0, f"本次所说的“{r['alias']}”指{r['a']}。")
    return ("\n".join(h), q)


def run():
    init()
    verify("eval")
    panel = get(D / "panel.gz")
    idx = np.array([32 * i + j for i in range(216) for j in range(4)])
    rows = [panel[j] for j in idx]
    pairs = [variant(r, m) for m in MODES for r in rows]
    models = prior()
    reader = Reader("B", "mps")
    bank = {}
    qs = sorted({clean(q, "scope") for h, q in pairs}, key=lambda s: (len(s), s))
    for i in range(0, len(qs), 16):
        block = qs[i : i + 16]
        bank.update(
            zip(block, reader.encode([state([s]) for s in block])[0], strict=True)
        )
    vec = np.stack([bank[clean(q, "scope")] for h, q in pairs])
    _, p, ev = prior_predict(models, pairs, vec)
    extra, mask, _ = compute(pairs, ev, ["joint"])
    score = {BASE: p}
    for k in [MAIN, "joint-ce-42"]:
        score[k] = apply(weight(k, read(D / "fit.json")), p, ev, extra["joint"], mask)
    out = {}
    y = np.array([v["y"] for v in rows]).reshape(216, 4)
    with np.load(D / "scores.npz") as z:
        for k, s in score.items():
            a = decode(s).reshape(5, 216, 4)
            assert np.array_equal(a[0].ravel(), decode(z[k][idx]))
            out[k] = {}
            for m, t in zip(MODES, a, strict=True):
                hit = t == y
                out[k][m] = dict(
                    main=float(endpoints(hit).mean()),
                    withdraw=int(hit[:, :2].all(1).sum()),
                    restore=int(hit[:, 2:].all(1).sum()),
                    changed=int((t != a[0]).sum()),
                    correct=int(hit.sum()),
                )
    save(D / "interventions.gz", pairs)
    np.savez_compressed(D / "sensitivity.npz", **score)
    write(
        D / "sensitivity.json",
        dict(
            plan=sha(ROOT / "docs/plans/r130-sensitivity.md"),
            scores=sha(D / "sensitivity.npz"),
            inputs=sha(D / "interventions.gz"),
            results=out,
        ),
    )


if __name__ == "__main__":
    run()
