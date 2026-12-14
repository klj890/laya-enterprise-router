"""R42 C-only development replay with input ablations; no parameter fitting."""

import numpy as np
import torch
from r41_cases import (
    EV,
    DIR,
    sha,
    save,
    read,
    require,
    group,
    digest,
    SEEDS,
    requests,
)
from r42_vectors import bank, text
from r37_fit import head
from r33_study import predict
from r36_study import design
from r31_coverage import LABELS


def replay():
    out = {}
    for n in (36, 37):
        x = EV / f"r{n}"
        require(
            sha(x / "predictions.json") == read(x / "results.json")["predictions_sha"],
            "replay",
        )
        m = "B" if n == 36 else "C"
        data = read(x / ("new_long-paired.json" if n == 36 else "R37_long-paired.json"))
        measures = {}
        for key in ("exact", "keep", "switch", "multi_keep"):

            def avg(s):
                v = [
                    counts[key] for counts in data[m + str(s)].values() if key in counts
                ]
                return sum(i for i, j in v) / sum(j for i, j in v)

            measures[key] = sum(avg(s) for s in SEEDS) / 3
            stored = read(x / "results.json")["paired"][
                "new_long" if n == 36 else "R37_long"
            ][key]["means"][m]
            require(abs(stored - measures[key]) < 1e-10, "historic paired")
        out[n] = measures
    from audit_evidence_study import audit

    verified = read(EV / "r38-r40-audit.json")
    for n in (38, 39, 40):
        import json

        v = audit(n)
        require(json.loads(json.dumps(v)) == verified["rounds"][str(n)], "prior replay")
        out[n] = v["predictions"]
    return out


def baseline(net, bank_, rows, hs):
    z = design(
        np.stack(
            [
                [bank_[(r["q"],)], bank_[(h, r["q"])] if h else bank_[(r["q"],)]]
                for r, h in zip(rows, hs, strict=True)
            ]
        ),
        [dict(h=h) for h in hs],
    )
    p = predict(net, z)[:, :3]
    return dict(actions=[LABELS[i] for i in p.argmax(1).tolist()], prob=p.tolist())


def paired(reqs, rows, pred):
    byid = {r["id"]: i for i, r in enumerate(rows)}
    qs = group([r for r in reqs if r["kind"] == "quad"], lambda r: r["family"])
    out = {}
    for f, g in qs.items():
        i = next(r["row"] for r in g if r["primary"])
        index = {(r["row"], r["col"]): byid[r["id"] + "#0"] for r in g}

        def ok(a, b):
            k = index[a, b]
            return pred["actions"][k] == rows[k]["action"]

        def odds(a, b):
            pr = pred["prob"][index[a, b]]
            return float(np.log(max(pr[1], 1e-12) / max(pr[0], 1e-12)))

        out[f] = dict(
            axis=g[0]["axis"],
            domain=g[0]["domain"],
            both=ok(i, i) and ok(i, 1 - i),
            all4=all(ok(a, b) for a in (0, 1) for b in (0, 1)),
            sham=ok(i, i) and ok(i, 2),
            direct=ok(i, i),
            retrieve=ok(i, 1 - i),
            interaction=odds(0, 0) + odds(1, 1) - odds(0, 1) - odds(1, 0),
            direction=odds(i, i) - odds(i, 1 - i) - abs(odds(i, i) - odds(i, 2)),
        )
    return out


def main():
    torch.set_num_threads(2)
    root = DIR["dev"]
    require(not (root / "results.json").exists(), "already scored")
    replayed = replay()
    reqs = requests("dev")
    rows, v = bank("dev")
    full = {}
    stats = {}
    for seed in SEEDS:
        net = head(f"C{seed}")
        for k in "FLON":
            name = k + str(seed)
            entry = baseline(net, v, rows, [text(r, k) for r in rows])
            full[name] = entry
            quads = paired(reqs, rows, entry)
            hits = [
                r["action"] == e for r, e in zip(rows, entry["actions"], strict=True)
            ]
            slices = {}
            for ix, r in enumerate(rows):
                for label in (
                    r["kind"],
                    r["kind"] + "_" + r["factor"],
                    r["kind"] + "_" + str(r["width"]),
                    "mixed"
                    if any(c.isascii() and c.isalpha() for c in r["q"])
                    else "no_latin",
                ):
                    b = slices.setdefault(label, [0, 0])
                    b[0] += int(hits[ix])
                    b[1] += 1
            stats[name] = dict(
                quad={
                    k: sum(t[k] for t in quads.values())
                    for k in ("both", "all4", "direct", "retrieve", "sham", "direction")
                },
                slices=slices,
                families=quads,
            )
            print(name, stats[name]["quad"]["both"], slices["system_8"])
    save(root / "predictions.json", dict(rows=digest(rows), methods=full))
    save(
        root / "results.json",
        dict(
            code=sha(__file__),
            replay=replayed,
            predictions=sha(root / "predictions.json"),
            results=stats,
        ),
    )


if __name__ == "__main__":
    main()
