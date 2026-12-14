"""Post hoc proof of identical inputs and paired checks under alternative wording."""

import sys
import numpy as np
from r93_fitdata import D, ROOT, read, write
from r94_panel import load, sha, pack
from r87_features import measures, clean, IDENT
from r102_audit import actions


def probes():
    rs = load()["natural"]
    idx = {r["id"]: i for i, r in enumerate(rs)}
    names = sorted({r["family"] for r in rs})
    pairs = {}

    def append(name, x, y, label, alt, notes=None):
        left, right = rs[x], rs[y]
        assert left["q"] == right["q"]
        if notes:
            left, right = [dict(q=left["q"], h=left["h"] + "\n" + s) for s in notes]
        pairs.setdefault(name, []).append(
            dict(
                family=f,
                left=left,
                right=right,
                labels=[label, alt],
                original=[x, y] if not notes else [],
            )
        )

    for f in names:

        def row(t):
            return idx[f + "/" + t]

        a = row("same/s/valid")
        b = row("ref/ref/two")
        code = IDENT.search(rs[row("ref/ref/one")]["h"])[0]
        append("revoke", a, row("revoke/s/valid"), 1, 0)
        append("choose", b, row("ref/ref/selected"), 3, 2)
        append("identifier", a, row("swap/s/valid"), 1, 0)
        append("unique", row("ref/ref/none"), row("ref/ref/one"), 3, 2)
        for i, notes in enumerate(
            [
                ("补充通知：上面的规定仍然有效。", "补充通知：上面的规定已经失效。"),
                (f"{code} 的这条规则继续适用。", f"{code} 的这条规则现已作废。"),
                ("刚核过，照上面那句话办。", "刚核过，别用上面那句话，已经撤回了。"),
            ]
        ):
            append(f"revoke{i}", a, a, 1, 0, notes)
        for i, notes in enumerate(
            [
                (f"更正，我还没选定{code}。", f"更正，我已经选定{code}。"),
                (
                    f"两项仍在考虑，{code}也在其中，尚未决定。",
                    f"两项里我只问{code}，另一项不用看。",
                ),
                ("这俩我还没挑好。", f"就看{code}吧。"),
            ]
        ):
            append(f"choose{i}", b, b, 3, 2, notes)
    return pairs


def run():
    from r99_infer import torch, Reader, state, models, verify, infer, design

    torch.set_num_threads(2)
    verify()
    assert torch.backends.mps.is_available()
    reader = Reader("B", "mps")
    qs = sorted(
        {clean(r["q"], "scope") for v in load().values() for r in v},
        key=lambda s: (len(s), s),
    )
    bank = {}
    for j in range(0, len(qs), 16):
        block = qs[j : j + 16]
        bank.update(
            zip(block, reader.encode([state([s]) for s in block])[0], strict=True)
        )
    pairs = probes()
    (D / "probes.json.gz").write_bytes(pack(pairs))
    rows = [r[side] for rs in pairs.values() for r in rs for side in ("left", "right")]
    z = design(
        "QL",
        np.stack([bank[clean(r["q"], "scope")] for r in rows]),
        measures(rows, "scope"),
    )
    out = {}
    for k, (mode, m) in models().items():
        out[k] = infer(m, z).reshape(len(pairs), 80, 2, 4)
    np.savez_compressed(D / "probe-p.npz", **out)
    write(
        D / "probe-run.json",
        dict(
            plan=sha(ROOT / "docs/plans/r101-collision.md"),
            device=reader.device,
            dtype=reader.dtype,
            hash=sha(D / "probe-p.npz"),
            rows=len(rows),
            heads=len(out),
            queries=len(qs),
        ),
    )


def audit():
    pairs = probes()
    assert pack(pairs) == (D / "probes.json.gz").read_bytes()
    cfg = read(D / "probe-run.json")
    assert cfg["plan"] == sha(ROOT / "docs/plans/r101-collision.md") and cfg[
        "hash"
    ] == sha(D / "probe-p.npz")
    record = {}
    with np.load(D / "natural-p.npz") as f, np.load(D / "probe-p.npz") as p:
        assert len(f) == len(p) == 51
        previous = {k: actions(v) for k, v in f.items()}
        prob = {
            k: actions(v.reshape(-1, 4)).reshape(len(pairs), 80, 2)
            for k, v in p.items()
        }
        for i, (key, v) in enumerate(pairs.items()):
            z = measures([r[s] for r in v for s in ("left", "right")], "scope").reshape(
                80, 2, 77
            )
            diff = z[:, 0] != z[:, 1]
            identical = ~diff.any(1)
            data = {}
            for k, t in prob.items():
                act = t[i]
                assert np.array_equal(act[identical, 0], act[identical, 1])
                if v[0]["original"]:
                    assert np.array_equal(
                        act, previous[k][np.array([r["original"] for r in v])]
                    )
                hit = act == np.array([r["labels"] for r in v])
                data[k] = dict(
                    both=int(hit.all(1).sum()),
                    first=int(hit[:, 0].sum()),
                    second=int(hit[:, 1].sum()),
                    same=int((act[:, 0] == act[:, 1]).sum()),
                )
            record[key] = dict(
                equal=int(identical.sum()),
                bound=int((~identical).sum()),
                different_columns=np.where(diff.any(0))[0].tolist(),
                families=[r["family"] for j, r in enumerate(v) if identical[j]],
                results=data,
            )
    write(D / "collision.json", record)


if __name__ == "__main__":
    if sys.argv[1:] == ["--infer"]:
        run()
    audit()
