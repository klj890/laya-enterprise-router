"""R38--40 fixed evidence interventions. No training, no access to reserved data."""

from collections import Counter
from datetime import datetime, timezone
import random
import re
import sys
from time import perf_counter
import torch
import numpy as np
from r31_coverage import (
    ROOT,
    EV,
    OUT,
    LABELS,
    lines,
    read,
    save,
    norm,
    require,
    sha,
    digest,
)
from r32_vectors import TRAIN, flatten, model, encode
from r32_quality import compare
from r37_fit import head, SEEDS, CACHE
import r37_study as prior
import r37_validation as author
from r36_study import design, predict

PLAN = ROOT / "docs/plans/r38-r40-evidence.md"
KINDS = dict(
    missing="retrieve",
    invalid="retrieve",
    valid="direct",
    ambiguous="clarify",
    tool="live_tool",
    transform="direct",
)


def folder(n):
    require(n in (38, 39, 40), "round")
    return EV / f"r{n}"


def choose(q, h):
    def grams(text):
        s = norm(text)
        return set(zip(s, s[1:]))

    target = grams(q)
    best = 0.0
    selected = ""
    for text in re.split(r"\n+|(?<=[。！？!?])[^\S\n]+", h):
        text = text.strip()
        g = grams(text)
        score = 2 * len(target & g) / max(len(target) + len(g), 1)
        if score > best:
            selected, best = text, score
    return selected


def recovered():
    rng = random.Random(73734)
    truth = iter(lines(prior.V))
    result = []
    for label, s, sep in [
        ("short", author.SHORT, "\n"),
        ("2", author.DOUBLE, "\n\n"),
        ("4", author.FOUR, "\n\n"),
        ("8", author.EIGHT, "\n\n"),
    ]:
        for block in s.strip().split(sep):
            facets = [
                author.parse_facet(line) for line in block.split("|", 1)[1].splitlines()
            ]
            order = list(range(len(facets)))
            rng.shuffle(order)
            variants = list(range(3))
            rng.shuffle(variants)
            for v in variants:
                r = next(truth)
                frag = [f[v][0] for f in facets if f[v][0]]
                rng.shuffle(frag)
                require(
                    r["stratum"] == label and " ".join(frag) == r["history"],
                    "replay history",
                )
                for t, i in zip(r["tasks"], order, strict=True):
                    h, original = facets[i][v]
                    require(original == t, "replay task")
                    t.update(h=h)
                result.append(r)
    require(next(truth, None) is None and len(result) == 240, "replay size")
    return result


def controlled(n, blocks):
    rng = random.Random(n * 100 + 1)
    requests = []
    require(len(blocks) == len({b["family"] for b in blocks}) == 32, "family count")
    require(
        Counter(b["domain"] for b in blocks)
        == dict.fromkeys(["technical", "ops", "business", "admin"], 8),
        "domains",
    )
    for b in blocks:
        tasks = b["tasks"].copy()
        require(
            b["split"] == "validation" and b["family"].startswith(f"r{n}-"), "split"
        )
        require(
            Counter(t["factor"] for t in tasks)
            == Counter(
                [
                    "missing",
                    "invalid",
                    "invalid",
                    "valid",
                    "ambiguous",
                    "ambiguous",
                    "tool",
                    "transform",
                ]
            ),
            "mix",
        )
        rng.shuffle(tasks)
        perm = list(range(8))
        rng.shuffle(perm)
        for t in tasks:
            require(
                t["execution"] == KINDS[t["factor"]]
                and t["reason"]
                and norm(t["q"])
                and "\n" not in t["h"] + t["q"],
                "task",
            )
            if t["factor"] in ("invalid", "valid"):
                require(bool(t["h"]), "unsubstantiated")
        for width in [1, 2, 4, 8]:
            for j in range(0, 8, width):
                frags = [
                    tasks[i]["h"] for i in perm if j <= i < j + width and tasks[i]["h"]
                ]
                requests.append(
                    dict(
                        id=f"{b['family']}-{width}-{j}",
                        family=b["family"],
                        domain=b["domain"],
                        split="validation",
                        stratum=str(width),
                        history="\n".join(frags),
                        tasks=[
                            dict(
                                t,
                                action=t["execution"]
                                if t["execution"] in LABELS
                                else "skip",
                            )
                            for t in tasks[j : j + width]
                        ],
                    )
                )
    require(
        len({norm(t["q"]) for b in blocks for t in b["tasks"]}) == 256,
        "identical questions",
    )
    return requests


def expand(reqs):
    rows = []
    for r in reqs:
        for i, t in enumerate(r["tasks"]):
            require(t["h"] in r["history"], "absent evidence")
            rows.append(
                dict(
                    id=r["id"] + "#" + str(i),
                    request=r["id"],
                    family=r["family"],
                    q=t["q"],
                    h=r["history"],
                    oracle=t["h"],
                    action=t["action"],
                    factor=t["factor"],
                    execution=t["execution"],
                    width=len(r["tasks"]),
                    valid=t.get("valid"),
                    has_value=t.get("has_value"),
                )
            )
    return rows


def context(r, arm):
    h = r["h"]
    if arm.endswith("rev"):
        h = "\n".join(reversed(h.splitlines()))
    if arm[0] == "L":
        return choose(r["q"], h)
    if arm[0] == "F":
        return h
    require(arm in ("O", "N"), "method")
    return r["oracle"] if arm == "O" else ""


def lock(n):
    root = folder(n)
    require(not (root / "lock.json").exists(), "already locked")
    prior.verify_lock()
    manifest = prior.R / "manifest.json"
    require(
        all(sha(ROOT / k) == v for k, v in read(manifest).items()), "prior evidence"
    )
    files = [
        PLAN,
        manifest,
        ROOT / "scripts/evidence_study.py",
        ROOT / "scripts/evidence_latency.py",
        ROOT / "scripts/evidence_scores.py",
        prior.R / "lock.json",
        prior.R / "fit.json",
        prior.V,
        ROOT / "scripts/r37_validation.py",
    ]
    files.extend(CACHE / f"C{s}.npz" for s in SEEDS)
    checks = {}
    if n == 38:
        reqs = recovered()
    else:
        source = root / "blocks.jsonl"
        files.extend(
            [
                source,
                ROOT / f"scripts/r{n}_author.py",
                folder(n - 1) / "lock.json",
                folder(n - 1) / "results.json",
            ]
        )
        reqs = controlled(n, lines(source))
        old, _ = prior.previous()
        old += prior.fresh() + read(OUT / "development.json").get("direct", [])
        train = (
            [r for g in read(OUT / "train.json").values() for r in g]
            + flatten(lines(TRAIN), "train")
            + prior.prev.fresh("train")
        )
        archives = {"training_superset": train, "development": old}
        if n == 40:
            archives["r39"] = expand(read(folder(39) / "requests.json"))
        for name, data in archives.items():
            checks[name] = compare(data, expand(reqs))
            require(
                not any(
                    checks[name][k]
                    for k in (
                        "identical_pairs",
                        "common_queries",
                        "common_families",
                        "near_ge_08",
                    )
                ),
                checks,
            )
    save(root / "requests.json", reqs)
    files.append(root / "requests.json")
    save(
        root / "lock.json",
        dict(
            at=datetime.now(timezone.utc).isoformat(),
            checks=checks,
            files={str(f.relative_to(ROOT)): sha(f) for f in files},
        ),
    )
    print(n, len(reqs), len(expand(reqs)), checks, flush=True)


def verify(n):
    root = folder(n)
    require(
        all(sha(ROOT / k) == v for k, v in read(root / "lock.json")["files"].items()),
        "file drift",
    )
    return read(root / "requests.json")


def infer(n):
    root = folder(n)
    rows = expand(verify(n))
    require(not (root / "predictions.json").exists(), "predicted")
    methods = ["F", "L", "O", "N"] + (["Frev", "Lrev"] if n == 40 else [])
    allrows = []
    layout = {}
    for key in methods:
        these = [
            dict(q=r["q"], h=context(r, key))
            for r in rows
            if not key.endswith("rev") or r["width"] == 8
        ]
        layout[key] = (len(allrows), len(allrows) + len(these))
        allrows.extend(these)
    start = perf_counter()
    agent = model()
    loaded = perf_counter()
    x, meta = encode(agent, allrows)
    end = perf_counter()
    features = design(x, allrows)
    predictions = {}
    for seed in SEEDS:
        p = predict(head("C" + str(seed)), features)[:, :3]
        require(torch.isfinite(p).all(), "nonfinite")
        for key, (i, j) in layout.items():
            predictions[key + str(seed)] = dict(
                actions=[LABELS[a] for a in p[i:j].argmax(1).tolist()],
                prob=p[i:j].tolist(),
            )
    if n == 38:
        prev = read(prior.R / "predictions.json")
        require(prev["ids"][-len(rows) :] == [r["id"] for r in rows], "id drift")
        for seed in SEEDS:
            require(
                predictions["F" + str(seed)]["actions"]
                == prev["methods"]["C" + str(seed)]["actions"][-len(rows) :],
                "replay drift",
            )
    save(
        root / "predictions.json",
        dict(
            lock=sha(root / "lock.json"),
            rows=digest(rows),
            inputs=digest(allrows),
            layout=layout,
            methods=predictions,
            load_s=loaded - start,
            seconds=end - loaded,
            torch=str(torch.__version__),
            device="MPS FP32, CPU FP32",
            vectors=digest([list(x.shape), float(np.mean(x))]),
            **meta,
        ),
    )
    print(n, len(allrows), meta["unique"], meta["max_tokens"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    {"lock": lock, "infer": infer}[sys.argv[1]](int(sys.argv[2]))
