"""R133-137. Only serialized messages are provided to the predictors."""

from collections import Counter, defaultdict
import json
import re
import unicodedata
import random
from r103_unified import ROOT, read, write, sha, msg, route
from r113_data import get

D = ROOT / "reports/evidence/r142"
K = ROOT / "checkpoints/r142"
PREV = D.parent / "r132"
P = ROOT / "docs/plans/r133-r142-single.md"
MAIN = "equal-full"
LABEL = "RSC"


def original(v, split):
    path = ROOT / f"data-v{v}/{split}.jsonl"
    for line in path.read_text().splitlines():
        a = json.loads(line)
        assert a["split"] == split
        yield dict(
            group=a["group_id"],
            conv=a.get("conversation_id", a["group_id"]),
            domain=a["domain"],
            state=a["state"],
            y=a["label"][0].upper(),
            kind=f"v{v}",
            source=f"v{v}{split}",
        )


def train():
    return [a for v in (2, 3) for a in original(v, "train")]


def singles():
    for j, line in enumerate((D / "singles.txt").read_text().splitlines()):
        if line.startswith("#"):
            domain = line.split()[1]
            continue
        y, kind, s = line.split(" ", 2)
        q, _, why = s.partition("｜")
        assert (y == "U") == bool(why)
        yield dict(
            group=f"s{j}",
            domain=domain,
            state=msg("", q),
            y=y,
            kind=kind,
            why=why,
            source="unclear" if why else "single",
        )


def paired():
    for j, line in enumerate((D / "history.txt").read_text().splitlines()):
        if line.startswith("#"):
            domain = line.split()[1]
            continue
        ys, q, *hs = line.split("|")
        assert len(hs) == len(ys) == 2
        for y, h in zip(ys, hs, strict=True):
            yield dict(
                group=f"h{j}",
                domain=domain,
                state=msg(h, q),
                y=y,
                kind="history",
                source="history",
            )


def evaluation():
    rows = [*singles(), *paired(), *original(2, "validation")]
    for i, r in enumerate(get(PREV / "panel.gz")[:6912]):
        if i % 32 != 26:
            rows.append(
                dict(
                    group=r["family"],
                    domain=r["domain"],
                    state=msg(r["h"], r["q"]),
                    y=route(r["y"]),
                    source="r132",
                    kind=r["id"].split("/")[-1],
                    idx=i,
                )
            )
    return rows


def norm(state):
    return tuple(
        (
            a["role"],
            re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", a["content"]).lower()),
        )
        for a in state
    )


def collisions(rows, q=False):
    table = defaultdict(Counter)
    for r in rows:
        table[norm(r["state"][-1:] if q else r["state"])][r["y"]] += 1
    return dict(
        unique=len(table),
        conflicts=sum(len(d) > 1 for d in table.values()),
        unavoidable=len(rows) - sum(max(d.values()) for d in table.values()),
    )


def sample(rows):
    out = set()
    rng = random.Random(137)
    for domain in sorted({a["domain"] for a in rows if a["kind"] == "v3"}):
        pool = sorted(
            {a["group"] for a in rows if a["domain"] == domain and a["kind"] == "v3"}
        )
        out.update(rng.sample(pool, 25))
    return out


def audit():
    a, b = train(), evaluation()
    assert all(r["state"][-1]["role"] == "user" and r["y"] in "RSCU" for r in a + b)
    assert not {r["group"] for r in a} & {r["group"] for r in b}
    assert not {r["conv"] for r in a} & {r.get("conv", r["group"]) for r in b}
    seen = {norm(r["state"]) for r in a}
    overlap = {r["group"] for r in b if norm(r["state"]) in seen}
    data = {"train": a}
    for r in b:
        data.setdefault(r["source"], []).append(r)
    assert len(sample(a)) == 100
    info = {}
    for name, rows in data.items():
        info[name] = dict(
            rows=len(rows),
            groups=len({r["group"] for r in rows}),
            counts=Counter(r["y"] for r in rows),
            full=collisions(rows),
            query=collisions(rows, True),
            last_train_overlap=sum(
                norm(r["state"][-1:]) in {norm(z["state"][-1:]) for z in a}
                for r in rows
            )
            if name in ("single", "history")
            else None,
        )
    print(info, overlap)
    assert not overlap and not any(x["full"]["conflicts"] for x in info.values())
    assert len(b) == 6952 and len(a) == 1500
    assert not collisions(a + b)["conflicts"]
    return dict(
        buckets=info,
        excluded=sorted(overlap),
        new_author_count=1,
        human_labels=0,
        all_full=collisions(a + b),
    )


def lock():
    info = audit()
    paths = [
        P,
        D / "singles.txt",
        D / "history.txt",
        PREV / "panel.gz",
        PREV / "scores.npz",
        ROOT / "checkpoints/run-3/policy.json",
        ROOT / "schema.json",
        ROOT / "data-v2/validation.jsonl",
        *[ROOT / f"data-v{v}/train.jsonl" for v in (2, 3)],
        *[ROOT / f"scripts/{n}.py" for n in ["r133_input", "r137_fit", "r138_eval"]],
    ]
    assert not (D / "lock.json").exists()
    write(
        D / "lock.json",
        dict(info=info, hashes={str(f.relative_to(ROOT)): sha(f) for f in paths}),
    )


def verify():
    for path, v in read(D / "lock.json")["hashes"].items():
        assert sha(ROOT / path) == v, path


if __name__ == "__main__":
    lock()
