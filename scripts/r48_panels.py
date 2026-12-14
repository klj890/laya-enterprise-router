"""Deterministic grouped panels. Only synthetic development inputs."""

import random
from collections import Counter, defaultdict
from pathlib import Path
from r41_cases import (
    EV,
    save,
    requests,
    lines,
    require,
    flatten,
    cases,
    sha,
    group,
    norm,
    display,
    route,
)
from weight_language import language
from r32_quality import compare

OUT = Path("checkpoints/r47/work")
OUT.mkdir(exist_ok=True)


def split_test(rows):
    out = {}
    for n in (3, 4):
        by = defaultdict(list)
        for r in rows:
            by[route(r["execution"]) if n == 3 else r["execution"]].append(r)
        take = {k: int(len(v) >= 2) for k, v in by.items()}
        left = round(len(rows) * 0.25) - sum(take.values())
        order = sorted(by, key=lambda k: -(len(by[k]) * 0.25 - take[k]))
        while left:
            for k in order:
                if left and take[k] < len(by[k]) // 2:
                    take[k] += 1
                    left -= 1
        fit = [r for k, v in by.items() for r in v[: -take[k]]]
        cal = [r for k, v in by.items() for r in v[-take[k] :]]
        out[n] = dict(
            fit=len(fit),
            cal=len(cal),
            take=take,
            overlaps={
                k: len(set(map(fn, fit)) & set(map(fn, cal)))
                for k, fn in [
                    ("family", lambda r: r["family"]),
                    ("component", lambda r: r["component"]),
                    ("q", lambda r: r["q"]),
                    ("input", lambda r: (r["q"], r["h"])),
                ]
            },
        )
    return out


def panel(reqs, train=False):
    rows = []
    for r in reqs:
        k = r["kind"]
        n = len(r["tasks"])
        if k not in ("quad", "system", "recover") and (
            train or k not in ("sham", "reverse")
        ):
            continue
        if train and k == "system" and n not in (1, 8):
            continue
        for i, t in enumerate(r["tasks"]):
            rows.append(
                dict(
                    id=r["id"] + "#" + str(i),
                    rid=r["id"],
                    family=r["family"],
                    component=r["component"],
                    domain=r["domain"],
                    kind=k,
                    width=n,
                    q=t["q"],
                    h="\n".join(r["frags"]),
                    factor=t["factor"],
                    execution=t["execution"],
                    axis=r.get("axis"),
                    primary=r.get("primary", False),
                    row=r.get("row"),
                    col=r.get("col"),
                )
            )
    return rows


def build_train():
    from r42_vectors import training_rows

    save(
        EV / "r47/row-split.json", split_test(training_rows(flatten(requests("train"))))
    )
    rows = panel(requests("train"), True)
    rng = random.Random(4701)
    for _, g in sorted(
        group(rows, lambda r: (r["domain"], r["kind"] == "quad")).items()
    ):
        cs = sorted(set(r["component"] for r in g))
        require(len(cs) == 16, "group")
        rng.shuffle(cs)
        for r in g:
            index = cs.index(r["component"])
            r.update(
                group_index=index,
                part="fit" if index < 8 else "temp" if index < 11 else "conf",
            )
    for k in ("family", "component", "q", "rid"):
        require(
            all(
                len({r["part"] for r in g}) == 1
                for g in group(rows, lambda r: r[k]).values()
            ),
            k,
        )
    save(
        EV / "r48/partition.json",
        {r["family"]: [r["part"], r["component"], r["group_index"]] for r in rows},
    )
    old = language()
    for j, r in enumerate(old):
        r.update(
            id=str(j),
            rid=str(j),
            width=1,
            domain="language",
            factor=r["kind"],
            kind="language",
            execution="direct" if r["action"] == "skip" else r["action"],
        )
    return dict(train=rows, dev=panel(requests("dev")), lang=old)


def new(s, previous):
    p = EV / "r52" / (s + ".jsonl")
    b = lines(p)
    require(Counter(r["kind"] for r in b) == dict(quad=64, system=32), "sizes")
    require(len({r["family"] for r in b}) == 96, "family")
    counts = Counter((r["domain"], r.get("axis")) for r in b)
    require(
        len(counts) == 20 and all(v == (4 if a else 8) for (_, a), v in counts.items()),
        "balance",
    )
    req = list(cases(b, s))
    require(len(req) == 64 * 6 + 32 * 21, "volume")
    for r in req:
        if r["kind"] == "system":
            require(len(set(r["frags"])) == len(r["frags"]), "identical segment")
    rows = panel(req)
    require(
        all(
            len({r["family"] for r in g}) == 1
            for g in group(rows, lambda r: norm(r["q"])).values()
        ),
        "duplicate question",
    )
    checks = {k: compare(v, rows) for k, v in previous.items()}
    for v in checks.values():
        require(
            not any(
                v[k]
                for k in (
                    "common_queries",
                    "identical_pairs",
                    "common_families",
                    "near_ge_08",
                )
            ),
            v,
        )
    require(
        all(
            len({r["execution"] for r in g}) == 1
            for g in group(rows, lambda r: (r["q"], r["h"])).values()
        ),
        "contradiction",
    )
    save(
        EV / "r52" / (s + "-checks.json"),
        dict(source=sha(p), overlap=checks, rows=len(rows)),
    )
    return rows, {r["id"]: display(r) for r in req if r["kind"] == "system"}


def main():
    import sys

    if sys.argv[1] == "train":
        data = build_train()
        save(OUT / "train.json", data)
        print(
            Counter(r["part"] for r in data["train"]),
            len(data["dev"]),
            len(data["lang"]),
        )
    else:
        data = {}
        raw = {}
        prev = {s: flatten(requests(s)) for s in ("train", "dev", "A", "B")}
        for s in ("North", "South"):
            rows, work = new(s, prev)
            prev[s] = data[s] = rows
            raw.update(work)
        save(OUT / "confirm.json", data)
        save(OUT / "messages.json", raw)
        print({k: len(v) for k, v in data.items()}, len(raw))


if __name__ == "__main__":
    main()
