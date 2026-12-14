"""Input locks and independent one-action development panels."""

from collections import Counter, defaultdict
from itertools import product
from r133_input import (
    ROOT,
    D as OLD,
    K as HEAD,
    train,
    norm,
    collisions,
    msg,
    route,
    evaluation,
    get,
    read,
    write,
    sha,
)

D = OLD.parent / "r152"
K = ROOT / "checkpoints/r152"
BASE = "R142"
MAIN = "equal-hard-rank"
LABEL = "RSC"
ARMS = [
    "-".join(z) for z in product(("pool", "equal"), ("plain", "hard"), ("ce", "rank"))
]
PANELS = (
    "single",
    "history",
    "old_single",
    "old_history",
    "v2validation",
    "r132",
    "r112",
)
OTHER = OLD.parent / "r112/rows.json.gz"


def fresh():
    for filename in ("new.txt", "context.txt"):
        for i, line in enumerate((D / filename).read_text().splitlines()):
            if line.startswith("# "):
                domain = line[2:]
            elif filename == "new.txt":
                y, kind, s = line.split(" ", 2)
                q, _, why = s.partition("｜")
                assert (y == "U") == bool(why)
                yield dict(
                    group=f"single{i}",
                    source="unclear" if why else "single",
                    domain=domain,
                    kind=kind,
                    state=msg("", q),
                    y=y,
                    why=why,
                )
            else:
                ys, q, h1, h2 = line.split("|")
                for y, h in zip(ys, (h1, h2), strict=True):
                    yield dict(
                        group=f"history{i}",
                        source="history",
                        domain=domain,
                        kind="context",
                        state=msg(h, q),
                        y=y,
                    )


def dev():
    rows = list(fresh())
    for i, r in enumerate(evaluation()):
        if r["source"] == "unclear":
            continue
        name = r["source"]
        rows.append(
            dict(
                r,
                prev=i,
                source="old_" + name if name in ("single", "history") else name,
            )
        )
    for r in get(OTHER):
        rows.append(
            dict(
                source="r112",
                group=r["family"],
                domain=r["domain"],
                kind=r["kind"],
                author=r["author"],
                state=msg(r["h"], r["q"]),
                y=route(r["y"]),
            )
        )
    return rows


def buckets(rows):
    ix = defaultdict(list)
    for i, r in enumerate(rows):
        ix[r["source"]].append(i)
        if r["source"] == "r112":
            ix[r["author"]].append(i)
        if r["source"] == "single":
            ix[r["domain"]].append(i)
            ix[r["kind"]].append(i)
    return dict(ix)


def audit():
    a, b = train(), dev()
    assert len(a) == 1500 and len(b) == 8240 and len(list(fresh())) == 192
    assert len({r["group"] for r in a}) == 700
    assert not {r["group"] for r in a} & {r["group"] for r in b}
    assert not {r["conv"] for r in a} & {r.get("conv", r["group"]) for r in b}
    seen = {norm(r["state"]) for r in a}
    questions = {norm(r["state"][-1:]) for r in a}
    assert not {norm(r["state"]) for r in b} & seen
    assert not {norm(r["state"]) for r in b[:192]} & {norm(r["state"]) for r in b[192:]}
    assert all(
        r["y"] in LABEL + "U" and r["state"][-1]["role"] == "user" for r in a + b
    )
    info = {}
    for name, ix in buckets(b).items():
        if name not in (*PANELS, "unclear", "Clay", "Reed"):
            continue
        rows = [b[i] for i in ix]
        info[name] = dict(
            n=len(ix),
            families=len({r["group"] for r in rows}),
            y=Counter(r["y"] for r in rows),
            full=collisions(rows),
            question=collisions(rows, True),
            same_final_train=sum(norm(r["state"][-1:]) in questions for r in rows),
        )
        assert info[name]["full"]["conflicts"] == 0, (name, info[name])
    assert not collisions(a + b)["conflicts"]
    return dict(groups=info, full=collisions(a + b), excluded=[], human_reviews=0)


def lock():
    info = audit()
    paths = [
        ROOT / "docs/plans/r143-r152-ranking.md",
        D / "new.txt",
        D / "context.txt",
        OTHER,
        OLD / "lock.json",
        OLD / "scores.npz",
        OLD / "fit.json",
        HEAD / "models.npz",
        ROOT / "schema.json",
        ROOT / "checkpoints/run-3/policy.json",
        *[ROOT / f"data-v{v}/train.jsonl" for v in (2, 3)],
        *[ROOT / f"scripts/{n}.py" for n in ["r143_data", "r146_fit", "r149_eval"]],
    ]
    paths += [ROOT / p for p in read(OLD / "lock.json")["hashes"]]
    assert not (D / "lock.json").exists()
    write(
        D / "lock.json",
        dict(info=info, hashes={str(f.relative_to(ROOT)): sha(f) for f in paths}),
    )


def verify():
    for path, h in read(D / "lock.json")["hashes"].items():
        assert sha(ROOT / path) == h, path


if __name__ == "__main__":
    lock()
