"""R37 preparation, locked confirmation and regression inference."""

from collections import Counter
from datetime import datetime, timezone
from time import perf_counter
from itertools import combinations
import sys
import numpy as np
import torch
from r31_coverage import (
    read,
    save,
    lines,
    digest,
    require,
    group,
    sha,
    ROOT,
    OUT,
    LABELS,
    norm,
)
from r32_quality import compare
from r32_vectors import flatten, TRAIN, model, encode
import r36_study as prev
from r37_fit import CACHE, PLAN, R, head, SEEDS, ARMS

V = R / "validation.jsonl"


def fresh():
    data = lines(V)
    rows = flatten(data, "validation")
    for r, t in zip(rows, (t for u in data for t in u["tasks"]), strict=True):
        r.update(
            source="R37", factor=t["factor"], has_value=t["has_value"], valid=t["valid"]
        )
    return rows


def previous():
    dev, x = prev.load("dev")
    reg = prev.regression()
    past = prev.fresh("validation")
    rows = dev + reg + past
    record = read(prev.R / "predictions.json")
    require(record["rows"] == digest(rows), "regression drift")
    z = np.concatenate(
        [x, prev.vectors("regression", reg), prev.vectors("confirmation", past)]
    )
    return rows, z


def qc():
    prev.prior()
    prev.verify_lock()
    require(
        all(sha(ROOT / p) == v for p, v in read(prev.R / "manifest.json").items()),
        "R36",
    )
    rs = lines(V)
    require(len(set(r["id"] for r in rs)) == len(rs) == 240, "requests")
    n = Counter()
    changed = Counter()
    for family in group(rs, lambda r: r["family"]).values():
        require(
            len(family) == 3 and len({norm(r["history"]) for r in family}) == 3,
            "history",
        )
        require(
            len({tuple(t["q"] for t in r["tasks"]) for r in family}) == 1,
            "different tasks",
        )
        k = len(family[0]["tasks"])
        n[k] += 1
        ds = [
            sum(
                a["action"] != b["action"]
                for a, b in zip(left["tasks"], r["tasks"], strict=True)
            )
            for left, r in combinations(family, 2)
        ]
        changed.update(ds)
        require(
            k == 1 or any(d >= 2 and (k == 2 or d < k) for d in ds),
            "insufficient multi changes",
        )
    require(n == {1: 32, 2: 16, 4: 16, 8: 16}, "buckets")
    val = fresh()
    require(
        all(
            r["action"] in LABELS
            and r["execution"]
            in (("direct", "live_tool") if r["action"] == "skip" else (r["action"],))
            for r in val
        ),
        "actions",
    )
    require(
        len({(norm(r["q"]), norm(r["h"])) for r in val}) == len(val) == 768, "duplicate"
    )
    reg, _ = previous()
    tr = (
        [r for rows in read(OUT / "train.json").values() for r in rows]
        + flatten(lines(TRAIN), "train")
        + prev.fresh("train")
    )
    checks = {
        k: compare(data, val)
        for k, data in [
            ("training_superset", tr),
            (
                "development",
                reg + [r for r in read(OUT / "development.json").get("direct", [])],
            ),
        ]
    }
    require(
        all(
            not any(c[k] for k in ("identical_pairs", "near_ge_08", "common_families"))
            for c in checks.values()
        ),
        checks,
    )
    return dict(
        sha=sha(V),
        families=n,
        requests=len(rs),
        items=len(val),
        changes=changed,
        checks=checks,
        labels=Counter(r["action"] for r in val),
        factors=Counter(r["factor"] for r in val),
    )


def lock():
    require(
        not (R / "lock.json").exists() and not (R / "predictions.json").exists(),
        "locked",
    )
    fit = read(R / "fit.json")
    require(
        fit["code"] == sha(ROOT / "scripts/r37_fit.py")
        and fit["plan"] == sha(PLAN)
        and fit["cv"] == sha(R / "cv.json"),
        "training code drift",
    )
    require(set(fit["runs"]) == {a + str(i) for a in ARMS for i in SEEDS}, "incomplete")
    checks = qc()
    print(checks)
    save(R / "qc.json", checks)
    files = [
        PLAN,
        V,
        R / "qc.json",
        R / "cv.json",
        R / "fit.json",
        prev.R / "manifest.json",
        *sorted((ROOT / "scripts").glob("r37_*.py")),
    ]
    for k, v in fit["runs"].items():
        p = CACHE / (k + ".npz")
        require(sha(p) == v["sha"], "head")
        files.append(p)
    save(
        R / "lock.json",
        dict(
            at=datetime.now(timezone.utc).isoformat(),
            primary="J vs C",
            files={str(p.relative_to(ROOT)): sha(p) for p in files},
        ),
    )


def verify_lock():
    require(
        all(sha(ROOT / p) == v for p, v in read(R / "lock.json")["files"].items()),
        "lock drift",
    )


def confirm():
    verify_lock()
    require(not (R / "predictions.json").exists(), "already scored")
    old, x = previous()
    val = fresh()
    t = perf_counter()
    agent = model()
    start = perf_counter()
    y, meta = encode(agent, val)
    end = perf_counter()
    path = CACHE / "validation.npy"
    np.save(path, y)
    save(
        R / "encoding.json",
        dict(
            sha=sha(path),
            rows=digest(val),
            load_s=start - t,
            seconds=end - start,
            device="MPS FP32",
            torch=str(torch.__version__),
            **meta,
        ),
    )
    z = prev.design(np.concatenate([x, y]), old + val)
    ref = read(prev.R / "predictions.json")["methods"]
    methods = {}
    for k in read(R / "fit.json")["runs"]:
        p = prev.predict(head(k), z)[:, :3]
        require(torch.isfinite(p).all(), "nonfinite")
        a = [LABELS[i] for i in p.argmax(1).tolist()]
        if k[0] == "C":
            require(a[: len(old)] == ref["B" + k[1:]]["actions"], "baseline drift")
        methods[k] = dict(actions=a, prob=p.tolist())
    save(
        R / "predictions.json",
        dict(
            lock=sha(R / "lock.json"),
            ids=[r["id"] for r in old + val],
            rows=digest(old + val),
            methods=methods,
        ),
    )
    print(len(old), len(val), len(methods), meta["max_tokens"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    {"lock": lock, "confirm": confirm}[sys.argv[1]]()
