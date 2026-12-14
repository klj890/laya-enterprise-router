"""Post hoc source availability. Original labels stay frozen."""

import numpy as np
from r123_panel import D, ROOT, BASE, MAIN, get, save, read, write, verify, sha
from r126_models import (
    init,
    Reader,
    state,
    prior,
    prior_predict,
    clean,
    compute,
    weight,
    apply,
)
from r120_score import decode


def inputs():
    cases = []
    for i, v in enumerate(get(D / "panel.gz")[26:6912:32]):
        assert v["tag"] == "no_scope"
        a, b, f = v["a"], v["b"], v["f"]
        fact = v["a"] if i % 2 else v["b"]
        common = (
            "\n".join(v["h"].splitlines()[:2])
            + f"\n最新更正只撤销了这两家中一家关于{f}的原规定。"
        )
        q = f"{a}和{b}中，哪一家的{f}规定被撤销了？"
        for label, s in zip(
            "RCD",
            [
                "正式更正全文已在内部规则库归档，按两家名称都可查到。",
                "更正仅在我手中的纸质原件上，未收录在任何可查询的资料库里。扫描件上的对象名模糊了，我可以补拍。",
                f"更正原件核对无误：被撤销的是{fact}的规定。",
            ],
            strict=True,
        ):
            cases.append(dict(family=v["family"], h=common + s, q=q, y=label))
    return cases


def run():
    init()
    verify("eval")
    rows = inputs()
    pairs = [(v["h"], v["q"]) for v in rows]
    reader = Reader("B", "mps")
    qs = [state([clean(v["q"], "scope")]) for v in rows[::3]]
    x = np.repeat(
        np.concatenate(
            [reader.encode(qs[i : i + 16])[0] for i in range(0, len(qs), 16)]
        ),
        3,
        axis=0,
    )
    p, b, ev = prior_predict(prior(), pairs, x)
    results = {"R92": p, BASE: b}
    extra, mask, _ = compute(pairs, ev, ["joint"])
    for k in (MAIN, "joint-ce-42"):
        results[k] = apply(weight(k, read(D / "fit.json")), b, ev, extra["joint"], mask)
    save(D / "source.gz", rows)
    np.savez_compressed(D / "source.npz", **results)
    report()


def report():
    rows = get(D / "panel.gz")[:6912]
    y = np.array([v["y"] for v in rows])
    mask = np.array([v["tag"] == "no_scope" for v in rows])
    assert mask.sum() == 216
    alt = y.copy()
    alt[mask] = "R"
    groups = {}
    with np.load(D / "scores.npz") as primary, np.load(D / "source.npz") as other:
        for k in primary.files:
            pred = decode(primary[k][:6912])
            ok = pred == y
            one = ok.copy()
            one[26] = pred[26] == "R"
            groups[k] = dict(
                original=int(ok.sum()),
                drop=int(ok[~mask].sum()),
                first_retrieve=int(one.sum()),
                all_retrieve=int((pred == alt).sum()),
            )
            if k in other:
                a = decode(other[k]).reshape(-1, 3)
                match = a == np.array(list("RCD"))
                groups[k].update(
                    correct=match.sum(0).tolist(),
                    three=int(match.all(1).sum()),
                    both=int(match[:, :2].all(1).sum()),
                    unchanged=int((a[:, 0] == a[:, 1]).sum()),
                    cm=[[int((a[:, i] == c).sum()) for c in "RDTC"] for i in range(3)],
                )
    write(
        D / "source.json",
        dict(
            note="Original item not understood. No usable human label.",
            plan=sha(ROOT / "docs/plans/r131-source.md"),
            inputs=sha(D / "source.gz"),
            scores=sha(D / "source.npz"),
            groups=groups,
        ),
    )


if __name__ == "__main__":
    run()
