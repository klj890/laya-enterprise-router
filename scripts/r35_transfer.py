"""Scale transfer controls. Fixed seed, no validation inputs or selection."""

from r31_coverage import save, sha, require
from r32_vectors import load
from r33_study import fit, features, dump, arrange, allocation, MODELS
import numpy as np
import torch

ARMS = ("base", "quarter", "half")


def main():
    torch.set_num_threads(2)
    old, x = load("old")
    new, u = load("new")
    rows = old + new
    _, units, split = arrange(rows)
    z = features(
        torch.from_numpy(np.concatenate([x, u])),
        torch.tensor([float(bool(r["h"])) for r in rows]),
        "M0",
    )
    plans = allocation(rows, units, {k: 1 for k in split}, 0, 42)
    log = {}
    prev = set()
    for name in ARMS:
        selected = plans[name]
        require(prev < set(selected), "non-nested controls")
        prev = set(selected)
        idx = sorted(i for k in selected for i in units[k])
        head, record = fit(z, rows, idx, "M0", 42)
        record.update(groups=selected, sha=dump(head, name))
        log[name] = record
    save(MODELS / "transfer.json", dict(code=sha(__file__), full=log))


if __name__ == "__main__":
    main()
