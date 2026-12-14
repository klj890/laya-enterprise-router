"""Materialize immutable request families. This module never inspects predictions."""

from collections import Counter
import random
import sys
from r31_coverage import EV, ROOT, read, sha, digest, save, norm, group, lines, require
from r32_quality import compare

D = ROOT / "docs/plans"
CACHE = ROOT / "checkpoints/r41-research"
E = ("retrieve", "direct", "live_tool", "clarify")
SEEDS = (42, 17, 73)
DIR = {
    s: EV / f"r{n}"
    for s, n in zip(
        ["pilot", "train", "dev", "A", "B"], [41, 41, 42, 46, 46], strict=True
    )
}
AXES = ("object", "field", "scope", "time")
PLAN = [
    D / "r41-r46-rule-validity.md",
    D / "r41-author-contract.md",
    D / "r41-execution.md",
]


def source(s):
    return DIR[s] / (s + ".jsonl")


def requests(s):
    return read(DIR[s] / (s + "-requests.json"))


def route(e):
    return "skip" if e in ("live_tool", "direct") else e


def primary(blocks):
    rng = random.Random(4146)
    out = {}
    for _, g in sorted(
        group(
            [r for r in blocks if r["kind"] == "quad"],
            lambda r: (r["domain"], r["axis"]),
        ).items()
    ):
        keys = sorted(r["family"] for r in g)
        rng.shuffle(keys)
        out.update({v: i % 2 for i, v in enumerate(keys)})
    return out


def cases(blocks, s):
    prim = primary(blocks)
    for b in blocks:
        f = b["family"]
        rng = random.Random("4147-" + f)

        def form(key, kind, ts, frags):
            require(all(x and "\n" not in x for x in frags), "invalid fragment")
            require(
                all(x["execution"] in E and x["q"] and x["reason"] for x in ts), "task"
            )
            return dict(
                source=s,
                split="train" if s in ("train", "pilot") else "validation",
                family=f,
                domain=b["domain"],
                id=f + "/" + key,
                kind=kind,
                frags=frags,
                tasks=ts,
                component=b.get("template", f),
            )

        if b["kind"] == "quad":
            require(
                b["axis"] in AXES and len(set(b["q"])) == len(set(b["h"])) == 2, "quad"
            )
            for i, q in enumerate(b["q"]):
                for j, h in enumerate([*b["h"], b["sham"][i]]):
                    ok = i == j or j == 2
                    t = dict(
                        q=q,
                        execution="direct" if ok else "retrieve",
                        factor="valid" if ok else "invalid",
                        axis=b["axis"],
                        sets=[[0]],
                        reason=b["reason"],
                    )
                    yield dict(
                        form(f"q{i}{j}", "quad", [t], [h]),
                        row=i,
                        col=j,
                        primary=i == prim[f],
                        axis=b["axis"],
                    )
        elif b["kind"] == "pressure":
            for t in b["tasks"]:
                require(
                    all(
                        all(0 <= k < len(b["fragments"]) for k in a) for a in t["sets"]
                    ),
                    "pressure spans",
                )
            yield dict(
                form("stress", "pressure", b["tasks"], b["fragments"]), case=b["case"]
            )
        else:
            items = b["tasks"].copy()
            require(
                b["kind"] == "system"
                and Counter(t["factor"] for t in items)
                == Counter(
                    "ambiguous ambiguous missing invalid invalid valid tool transform".split()
                ),
                "system",
            )
            rng.shuffle(items)
            order = list(range(8))
            rng.shuffle(order)
            amb = [i for i, t in enumerate(items) if t["factor"] == "ambiguous"]

            def make(start, width, mode):
                members = list(range(start, start + width))
                tasks = {}
                for i in members:
                    t = items[i]
                    u = {k: t[k] for k in ("q", "h", "execution", "factor", "reason")}
                    if t.get("axis"):
                        u["axis"] = t["axis"]
                    if (
                        mode == "multi"
                        and i in amb
                        or mode == "recover"
                        and i == amb[0]
                    ):
                        u.update(t["recovery"])
                    if mode == "sham" and i == amb[0]:
                        u["h"] = t["sham"]
                    u["slot"] = i
                    tasks[i] = u
                ordered = [i for i in order if i in tasks and tasks[i]["h"]]
                if mode == "reverse":
                    ordered.reverse()
                frags = [tasks[i]["h"] for i in ordered]
                for i, t in tasks.items():
                    del t["h"]
                    t["sets"] = [[ordered.index(i)]] if i in ordered else [[]]
                if mode in ("near", "filler"):
                    # Two equal-character neutral notes. Neither supplies a requested value.
                    x = norm(items[0]["q"])[:6]
                    frags.append(
                        (
                            "旁注"
                            + (x if mode == "near" else "档案室浅灰架"[: len(x)])
                            + "，只作索引。"
                        )
                    )
                return form(
                    f"{mode}-{width}-{start}", mode, list(tasks.values()), frags
                )

            for width in [1, 2, 4, 8]:
                for start in range(0, 8, width):
                    yield make(start, width, "system")
            for mode in ("recover", "sham", "multi", "reverse", "near", "filler"):
                yield make(0, 8, mode)


def flatten(reqs):
    return [
        dict(
            t,
            id=r["id"] + "#" + str(i),
            family=r["family"],
            request=r["id"],
            h="\n".join(r["frags"]),
            action=route(t["execution"]),
            domain=r["domain"],
            kind=r["kind"],
            component=r["component"],
            width=len(r["tasks"]),
            frags=r["frags"],
            split=r["split"],
            source=r["source"],
        )
        for r in reqs
        for i, t in enumerate(r["tasks"])
    ]


def bound(rows, key):
    groups = group(rows, key)
    cs = [Counter(i["execution"] for i in x) for x in groups.values()]
    return dict(
        unique=len(cs),
        conflicts=sum(len(c) > 1 for c in cs),
        best=sum(max(c.values()) for c in cs),
        n=len(rows),
    )


def display(r):
    qs = [t["q"] for t in r["tasks"]]
    cur = qs[0] if len(qs) == 1 else "\n".join(f"{j}. {q}" for j, q in enumerate(qs, 1))
    return [dict(role="user", content=x) for x in ("\n".join(r["frags"]), cur) if x]


def archive():
    from r32_vectors import TRAIN, flatten as flat
    from r31_coverage import OUT
    from r36_study import fresh
    from r37_study import fresh as recent

    return (
        [
            x
            for k in ("train", "development")
            for g in read(OUT / (k + ".json")).values()
            for x in g
        ]
        + flat(lines(TRAIN), "train")
        + fresh("train")
        + recent()
    )


def audit(s):
    path = source(s)
    blocks = lines(path)
    reqs = list(cases(blocks, s))
    rows = flatten(reqs)
    require(len(set(r["id"] for r in reqs)) == len(reqs), "duplicates")
    require(
        all(
            b["family"].startswith(("train" if s == "pilot" else s) + "-")
            for b in blocks
        ),
        "family",
    )
    sizes = Counter(b["kind"] for b in blocks)
    require(
        sizes == dict(quad=16, system=16)
        if s == "pilot"
        else sizes
        == dict(
            quad=64 if s == "dev" else 256,
            system=256 if s == "train" else 64,
            pressure=16,
        ),
        sizes,
    )
    require(len({b["family"] for b in blocks}) == len(blocks), "family count")
    for r in rows:
        require(all(0 <= i < len(r["frags"]) for g in r["sets"] for i in g), "index")
    counts = Counter((b["domain"], b["axis"]) for b in blocks if b["kind"] == "quad")
    require(len(counts) == 16 and len(set(counts.values())) == 1, "imbalance")
    controls = {
        k: bound(rows, fn)
        for k, fn in dict(
            visible=lambda r: (r["q"], r["h"]),
            normalized=lambda r: (norm(r["q"]), norm(r["h"])),
            question=lambda r: r["q"],
            material=lambda r: r["h"],
            form=lambda r: (len(r["q"]), len(r["h"]), r["q"][-1]),
        ).items()
    }
    require(not controls["visible"]["conflicts"], controls)
    require(
        all(
            len({r["family"] for r in g}) == 1
            for g in group(rows, lambda r: norm(r["q"])).values()
        ),
        "duplicate question across families",
    )
    checks = {}
    if s != "pilot":
        archive_rows = archive()
        from evidence_study import expand, folder
        from r36_study import regression, fresh

        archive_rows += regression() + fresh("validation")
        for n in (39, 40):
            archive_rows += expand(read(folder(n) / "requests.json"))
        prevs = ["train", "dev", "A", "B"]
        corpora = {
            "previous": archive_rows,
            **{p: flatten(requests(p)) for p in prevs[: prevs.index(s)]},
        }
        for key, x in corpora.items():
            checks[key] = compare(x, rows)
            require(
                not any(
                    checks[key][m]
                    for m in (
                        "identical_pairs",
                        "common_queries",
                        "common_families",
                        "near_ge_08",
                    )
                ),
                checks[key],
            )
    stats = dict(
        code=sha(__file__),
        source=sha(path),
        blocks=sizes,
        requests=len(reqs),
        items=len(rows),
        actions=Counter(r["execution"] for r in rows),
        spans=Counter(len(t["sets"][0]) for t in rows),
        bounds=controls,
        checks=checks,
        domains=Counter(b["domain"] for b in blocks),
        max_history=max(len(r["h"]) for r in rows),
        plan={p.name: sha(p) for p in PLAN},
        digest=digest(reqs),
    )
    save(DIR[s] / (s + "-requests.json"), reqs)
    save(DIR[s] / (s + "-qc.json"), stats)
    print(
        s,
        sizes,
        len(rows),
        controls["visible"],
        stats["max_history"],
        checks,
        flush=True,
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        audit(s)
