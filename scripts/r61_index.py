"""Post-unblinding negative control: false acceptance of a topical index."""

import numpy as np
import torch
from r54_panel import D, inputs, SOURCES, read, write, sha
from r59_predict import load_heads, verify, encode, infer
from r48_reader import Reader, views
from r53_features import select, lexical, design
from r52_audit import unpack
from r52_evaluate import group, SEEDS


def conditions():
    data = inputs()
    rows = sum([data[s] for s in SOURCES], [])
    out = {
        t: []
        for t in ("full", "delete", "near", "neutral", "delete_near", "delete_neutral")
    }
    for fam, g in group(
        [
            r
            for r in rows
            if r["kind"] == "delete"
            or r["kind"] in ("near", "neutral")
            or (r["kind"] == "system" and r["width"] == 8 and r["factor"] == "valid")
        ],
        lambda r: r["family"],
    ).items():
        z = {r["kind"]: r for r in g}
        assert len(z) == len(g) == 4
        out["full"].append(z["system"])
        out["delete"].append(z["delete"])
        for t in ("near", "neutral"):
            out[t].append(z[t])
            h, note = z[t]["h"].rsplit("\n", 1)
            assert h == z["system"]["h"] and note.endswith("不含条款。")
            out["delete_" + t].append(
                dict(z["delete"], h=z["delete"]["h"] + "\n" + note)
            )
    assert all(len(v) == 96 for v in out.values())
    return out


def run():
    verify()
    torch.set_num_threads(2)
    heads = load_heads()
    data = conditions()
    bank, _, meta = encode(data, Reader("B", "mps"))
    probs = {}
    for part, rows in data.items():
        z = views(rows, bank)
        signals = lexical(rows)
        for tag in ("B", "L", "QL", "plus"):
            x = z if tag == "B" else design(tag, z[:, :768], signals)
            for seed in SEEDS:
                key = (tag if tag == "B" else tag + "-8") + "-" + str(seed)
                probs[part + ":" + key] = infer(heads[key], x)
    np.savez_compressed(D / "index-p.npz", **probs)
    write(
        D / "index-meta.json",
        dict(
            meta=meta,
            code=sha(D.parents[2] / "scripts/r61_index.py"),
            plan=sha(D.parents[2] / "docs/plans/r61-index-audit.md"),
        ),
    )


def recount():
    data = conditions()
    with np.load(D / "index-p.npz", allow_pickle=False) as f:
        preds = {k: unpack(v) for k, v in f.items()}
    report = {}
    drift = {}
    for k in sorted({x.split(":")[1] for x in preds}):
        stats = {}
        for suffix in ("", "_neutral", "_near"):
            full = preds[(suffix[1:] or "full") + ":" + k]
            cut = preds["delete" + suffix + ":" + k]
            stats[suffix or "original"] = dict(
                direct=int(sum(full == 1)),
                retrieve=int(sum(cut == 0)),
                wrong_direct=int(sum(cut == 1)),
                wrong_skip=int(sum((cut == 1) | (cut == 2))),
                both=int(sum((full == 1) & (cut == 0))),
            )
        report[k] = stats
        a = read(D / "metrics.json")[k]
        drift[k] = [
            stats["original"]["both"] - a["primary"],
            stats["_near"]["direct"] - a["near"],
            stats["_neutral"]["direct"] - a["neutral"],
        ]
    chosen = {
        k: sum(select(r["q"], r["h"]) == r["h"].splitlines()[-1] for r in rows)
        for k, rows in data.items()
        if k not in ("full", "delete")
    }
    write(D / "index.json", dict(heads=report, chosen=chosen, delta_counts=drift))
    print(report["plus-8-42"], chosen)


if __name__ == "__main__":
    import sys

    if "--infer" in sys.argv:
        run()
    recount()
