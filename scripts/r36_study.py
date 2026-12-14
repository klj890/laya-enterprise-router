"""Fixed-budget R36. Stage boundaries keep validation out of model fitting."""

from collections import Counter
from datetime import datetime, timezone
from time import perf_counter
import random
import sys
import math
import resource
import platform
import numpy as np
import torch
from r31_coverage import (
    ROOT,
    EV,
    OUT,
    LABELS,
    read,
    save,
    sha,
    require,
    norm,
    group,
    lines,
    digest,
    shortcut,
    folds,
)
from r32_vectors import model, load, flatten, encode, TRAIN, VALID
from r32_quality import compare, linked
from r32_public import FILE
from r33_study import fit, features, predict, restore, network, SEEDS

R = EV / "r36"
CACHE = ROOT / "checkpoints/r36-research"
PLAN = ROOT / "docs/plans/r36-history-transfer.md"
ARMS = ("A", "S", "L", "B")
V = R / "validation.jsonl"
T = R / "train.jsonl"


def prior():
    data = read(EV / "r31-r35-manifest.json")
    data.update(read(EV / "r35-confirmation/lock.json")["files"])
    require(all(sha(ROOT / f) == h for f, h in data.items()), "prior drift")
    require(sha(FILE) == read(EV / "r32-controls/public.json")["sha"], "public drift")


def regression():
    a = flatten(lines(VALID), "validation") + flatten(lines(FILE), "external")
    b = flatten(lines(EV / "history-supplement/requests.jsonl"), "validation")
    for r in a:
        r["source"] = (
            ("R35_short" if r["stratum"][:4] != "long" else "R35_long")
            if r["split"] == "validation"
            else r["domain"]
        )
    for r in b:
        r["source"] = "history"
    return a + b


def fresh(split):
    raw = lines(T if split == "train" else V)
    rows = flatten(raw, split)
    for r, t in zip(rows, [t for g in raw for t in g["tasks"]], strict=True):
        r.update(has_value=t["has_value"], valid=t["valid"], source="R36")
    return rows


def embeddings(key, rows):
    path = CACHE / (key + ".npy")
    if key == "confirmation":
        verify_lock()
    require(not (R / (key + "-vectors.json")).exists(), "already encoded")
    t = perf_counter()
    agent = model()
    start = perf_counter()
    x, meta = encode(agent, rows)
    end = perf_counter()
    np.save(path, x)
    save(
        R / (key + "-vectors.json"),
        dict(
            rows=digest(rows),
            sha=sha(path),
            device="MPS FP32",
            hardware=platform.platform(),
            torch=str(torch.__version__),
            load_s=start - t,
            encoding_incl_first_s=end - start,
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            **meta,
        ),
    )
    print(key, len(rows), round(end - start, 2), meta["max_tokens"], flush=True)


def vectors(key, rows):
    meta = read(R / (key + "-vectors.json"))
    p = CACHE / (key + ".npy")
    require(digest(rows) == meta["rows"] and sha(p) == meta["sha"], "stale vectors")
    return np.load(p, allow_pickle=False)


def groups(rows):
    return group(range(len(rows)), lambda i: rows[i]["family"])


def check_data(path, split):
    reqs = lines(path)
    require(len({r["id"] for r in reqs}) == len(reqs), "id")
    raw = set()
    known = {}
    for r in reqs:
        require(
            r["split"] == split
            and r["domain"] in ("technical", "ops", "business", "admin"),
            "partition",
        )
        for t in r["tasks"]:
            a = t["action"]
            require(
                a in LABELS
                and t["execution"]
                in (("live_tool", "direct") if a == "skip" else (a,)),
                "execution",
            )
            require(
                t["reason"]
                and t["has_value"] in (None, 0, 1)
                and t["valid"] in (None, 0, 1),
                "missing conditions",
            )
            k = norm(t["q"]), norm(r["history"])
            require(k[0] and known.setdefault(k, a) == a, "conflicting labels")
        sig = norm(r["history"]), tuple(norm(t["q"]) for t in r["tasks"])
        require(sig not in raw, "duplicate request")
        raw.add(sig)
    bins = Counter()
    for g in group(reqs, lambda r: r["family"]).values():
        n = len(g[0]["tasks"])
        bins[n] += 1
        require(len(g) == (6 if n == 1 and split == "train" else 3), "variants")
        require(
            len({tuple(t["q"] for t in r["tasks"]) for r in g}) == 1, "task changed"
        )
        require(len({r["domain"] for r in g}) == 1, "domains")
    require(bins == {1: 36 if split == "train" else 30, 2: 12, 4: 12, 8: 12}, bins)
    return dict(
        sha=sha(path),
        requests=len(reqs),
        families=bins,
        actions=sum(len(r["tasks"]) for r in reqs),
    )


def hygiene():
    prior()
    a = check_data(T, "train")
    b = check_data(V, "validation")
    tr, va = fresh("train"), fresh("validation")
    archived = (
        [r for v in read(OUT / "train.json").values() for r in v]
        + flatten(lines(TRAIN), "train")
        + regression()
        + [r for v in read(OUT / "development.json").values() for r in v]
    )
    checks = {
        k: compare(x, y)
        for k, x, y in [
            ("train_validation", tr, va),
            ("archives_train", archived, tr),
            ("archives_validation", archived, va),
        ]
    }
    print(a, b, checks)
    require(
        all(
            not any(m[k] for k in ("identical_pairs", "near_ge_08", "common_families"))
            for m in checks.values()
        ),
        "cross-source overlap",
    )
    save(
        R / "qc.json",
        dict(
            train=a,
            validation=b,
            checks=checks,
            train_shortcut=shortcut(tr, folds(tr)),
            train_actions=Counter(r["action"] for r in tr),
        ),
    )


def allocation(new, rep):
    allowed = {
        r["family"] for r in lines(TRAIN) if r["authoring"] == "expanded-authored-facts"
    }
    old = groups(new)
    by = groups(rep)

    def signature(rows, ids):
        return len(ids) // len({rows[i]["request"] for i in ids}), rows[ids[0]][
            "domain"
        ]

    pools = group(sorted(allowed), lambda f: signature(new, old[f]))
    rng = random.Random(3601)
    for k in sorted(pools):
        rng.shuffle(pools[k])
    slots = {}
    for fam, ids in sorted(by.items()):
        k = signature(rep, ids)
        require(pools[k], "insufficient matching group " + str(k))
        victim = pools[k].pop()
        slots[victim] = fam
    return slots


def transfer(rows, x, new, extra, y, slots, arm):
    where = groups(rows)
    newgroups = groups(extra)
    out = rows.copy()
    z = x.copy()
    replaced = []
    for oldfam, newfam in slots.items():
        a, b = where[oldfam], newgroups[newfam]
        short = len({rows[i]["request"] for i in a}) == 6
        if arm == "A" or (arm == "S" and not short) or (arm == "L" and short):
            continue
        require(
            len(a) == len(b)
            and {rows[i]["domain"] for i in a} == {extra[j]["domain"] for j in b},
            "family mismatch",
        )
        for i, j in zip(a, b, strict=True):
            out[i], z[i] = extra[j], y[j]
        replaced.append(newfam)
    require(
        len(out) == 6786
        and len(groups(out)) == 1402
        and len({r["request"] for r in out}) == 4076,
        "budget",
    )
    require(Counter((r["request"], r["family"]) for r in new).total() == 3960, "R32")
    require(len(set(linked(out).values())) == 1212, "connected group drift")
    require(
        Counter(Counter(r["request"] for r in rows).values())
        == Counter(Counter(r["request"] for r in out).values()),
        "size mix",
    )
    return out, z, replaced


def design(x, rows):
    return features(
        torch.from_numpy(x), torch.tensor([float(bool(r["h"])) for r in rows]), "M0"
    )


def store_head(head, name):
    mu, sd, net = head
    p = CACHE / (name + ".npz")
    np.savez(
        p,
        mu=mu.numpy(),
        sd=sd.numpy(),
        **{k: v.numpy() for k, v in net.state_dict().items()},
    )
    return sha(p)


def head(name):
    p = CACHE / (name + ".npz")
    require(sha(p) == read(R / "fit.json")["fits"][name]["sha"], "weight drift")
    with np.load(p, allow_pickle=False) as state:
        net = network(len(state["mu"]), "M0")
        net.load_state_dict({k: torch.from_numpy(state[k]) for k in net.state_dict()})
        return torch.from_numpy(state["mu"]), torch.from_numpy(state["sd"]), net.eval()


def train():
    require(sha(T) == read(R / "qc.json")["train"]["sha"], "training drift")
    old, x = load("old")
    new, u = load("new")
    extra = fresh("train")
    y = vectors("replacements", extra)
    slots = allocation(new, extra)
    base = old + new
    z = np.concatenate([x, u])
    results = {}
    methods = {}
    for arm in ARMS:
        rows, batch, added = transfer(base, z, new, extra, y, slots, arm)
        features_ = design(batch, rows)
        methods[arm] = dict(
            sha=digest(rows),
            families=len(groups(rows)),
            replaced=added,
            labels=Counter(r["action"] for r in rows),
            domains=Counter(r["domain"] for r in rows),
            requests=len({r["request"] for r in rows}),
            steps=8 * math.ceil(len(rows) / 128),
        )
        for seed in SEEDS:
            h, record = fit(features_, rows, list(range(len(rows))), "M0", seed)
            if arm == "A" and seed == 42:
                ref = restore("M0")
                require(
                    all(
                        torch.equal(a, b)
                        for a, b in zip(
                            (*h[:2], *h[2].parameters()),
                            (*ref[:2], *ref[2].parameters()),
                            strict=True,
                        )
                    ),
                    "cannot reproduce archived M0",
                )
            key = f"{arm}{seed}"
            record.update(sha=store_head(h, key), arm=arm, seed=seed)
            results[key] = record
        print(arm, methods[arm]["labels"], flush=True)
    save(
        R / "fit.json",
        dict(
            code=sha(__file__),
            plan=sha(PLAN),
            slots=slots,
            methods=methods,
            fits=results,
            precision="CPU FP32",
            threads=torch.get_num_threads(),
        ),
    )


def lock():
    prior()
    require(
        not (R / "lock.json").exists()
        and not (R / "confirmation-vectors.json").exists(),
        "already locked",
    )
    require(read(R / "qc.json")["validation"]["sha"] == sha(V), "validation drift")
    paths = [
        PLAN,
        T,
        V,
        R / "fit.json",
        R / "qc.json",
        R / "replacements-vectors.json",
        R / "regression-vectors.json",
        EV / "r31-r35-manifest.json",
    ]
    paths += sorted((ROOT / "scripts").glob("r36_*.py"))
    paths += [CACHE / (k + ".npz") for k in read(R / "fit.json")["fits"]]
    save(
        R / "lock.json",
        dict(
            at=datetime.now(timezone.utc).isoformat(),
            primary="B42 vs A42",
            seeds=SEEDS,
            files={str(p.relative_to(ROOT)): sha(p) for p in paths},
        ),
    )


def verify_lock():
    require(
        all(sha(ROOT / k) == v for k, v in read(R / "lock.json")["files"].items()),
        "lock drift",
    )


def infer():
    verify_lock()
    require(not (R / "predictions.json").exists(), "predictions exist")
    dev, x = load("dev")
    reg = regression()
    blind = fresh("validation")
    rows = dev + reg + blind
    z = design(
        np.concatenate([x, vectors("regression", reg), vectors("confirmation", blind)]),
        rows,
    )
    pred = {}
    for key in read(R / "fit.json")["fits"]:
        h = head(key)
        t = perf_counter()
        p = predict(h, z)[:, :3]
        require(torch.isfinite(p).all(), "nonfinite")
        pred[key] = dict(
            actions=[LABELS[i] for i in p.argmax(1).tolist()],
            seconds=perf_counter() - t,
            prob=p.tolist(),
        )
    save(
        R / "predictions.json",
        dict(
            lock=sha(R / "lock.json"),
            ids=[r["id"] for r in rows],
            rows=digest(rows),
            methods=pred,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    stage = sys.argv[1]
    if stage == "regression":
        prior()
        embeddings(stage, regression())
    elif stage == "replacements":
        hygiene()
        embeddings(stage, fresh("train"))
    elif stage == "confirmation":
        embeddings(stage, fresh("validation"))
        infer()
    elif stage == "train":
        train()
    elif stage == "lock":
        lock()
    else:
        raise ValueError(stage)
