"""Build the frozen, independent unified development panel and audit overlaps."""

import sys
import random
import gzip
import json
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports/evidence/r112"
K = ROOT / "checkpoints/r112"
HEADS = dict(
    zip(
        ("R62", "R72", "R82", "R92", "R102"),
        (
            "plus-8-42",
            "new-111-0-8-42",
            "cross-inter-bind-42",
            "consistent-split-restore-42",
            "natural-cross-inv-ce-42",
        ),
        strict=True,
    )
)
ARMS = ["run3", "E3", "mix", *HEADS]
PRIMARY = "s mix valid mention wrong expired l live_valid direct garble none one two pick mix_valid".split()
ORDER = (
    PRIMARY
    + "revoke restore unrelated quote wrong_first wrong_last unpick repick".split()
)
GOLD = "RRDRRRTTDCC RCRD".replace(" ", "") + "RDDDD DCR".replace(" ", "")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=1) + "\n")


def route(a):
    return "S" if a in "DT" else a


def msg(h, q):
    return [dict(role="user", content=x) for x in (h, q) if x]


def families():
    for by in ("Clay", "Reed"):
        fs = [json.loads(x) for x in (D / f"{by}.jsonl").read_text().splitlines()]
        assert sorted(Counter(f["domain"] for f in fs).values()) == [6] * 4
        for i, f in enumerate(fs):
            assert set(f) == set(
                "domain s l mix valid mention wrong expired ref one two pick direct garble".split()
            )
            assert all(isinstance(x, str) and x.strip() for x in f.values())
            yield by, by + str(i + 1).zfill(2), f


def panel():
    rows = []
    for i, (by, fam, f) in enumerate(families()):
        v = f["valid"]
        pick = f["two"] + "\n" + f["pick"]
        revoke = (
            v
            + "\n"
            + (
                "刚收到修订，上述条款现已撤回，替代内容还没发。",
                "刚才给你的这条已被废止，新版另查。",
                "更正，前面那条不能再用，请重新找现行依据。",
            )[i % 3]
        )
        undo = (
            pick
            + "\n"
            + ("我收回刚才的选择，两项还没定下来。", "等等，我又犹豫了，两者先不选。")[
                i % 2
            ]
        )
        updates = [
            revoke,
            revoke + "\n最新决定取消撤回，原文已恢复生效。",
            v + "\n另一个部门的停车证通知已撤销，与上文无关。",
            v + "\n附文书课例句“上述条款已作废”，仅作示例，与本条无关。",
            f["wrong"] + "\n" + v,
            v + "\n" + f["wrong"],
            undo,
            undo + "\n最终决定如下。" + f["pick"],
        ]
        contexts = [
            "",
            "",
            v,
            f["mention"],
            f["wrong"],
            f["expired"],
            "",
            v,
            "",
            "",
            "",
            f["one"],
            f["two"],
            pick,
            v,
            *updates,
        ]
        queries = "s mix s s s s l l direct garble ref ref ref ref mix s s s s s s ref ref".split()
        for kind, y, h, key in zip(ORDER, GOLD, contexts, queries, strict=True):
            rows.append(
                dict(
                    id=fam + "/" + kind,
                    family=fam,
                    author=by,
                    domain=f["domain"],
                    kind=kind,
                    h=h,
                    q=f[key],
                    y=y,
                )
            )
    return rows


def blind(rows):
    out = [r for r in rows if r["kind"] in PRIMARY]
    random.Random(104023).shuffle(out)
    return out


def prepare():
    rows = panel()
    assert len(set(r["domain"] for r in rows)) == 8
    assert len({r["id"] for r in rows}) == 48 * 23
    pairs = {}
    for r in rows:
        key = (r["h"], r["q"])
        assert pairs.setdefault(key, r["y"]) == r["y"]
    (D / "rows.json.gz").write_bytes(
        gzip.compress(json.dumps(rows, ensure_ascii=False).encode(), mtime=0)
    )
    items = blind(rows)
    for j in range(6):
        (K / f"blind{j}.jsonl").write_text(
            "".join(
                json.dumps([i + 1, r["h"], r["q"]], ensure_ascii=False) + "\n"
                for i, r in enumerate(items)
                if i // 120 == j
            )
        )
    timed = []
    for i in range(48):
        for k in (i % 15, (i + 7) % 15):
            r = rows[i * len(ORDER) + k]
            timed.append(
                dict(id=r["id"], n=1, h=r["h"], qs=[r["q"]], state=msg(r["h"], r["q"]))
            )
    timed.extend(r for r in read(D.parent / "r102/timed.json") if r["n"] > 1)
    assert Counter(r["n"] for r in timed) == {1: 96, 2: 16, 4: 16, 8: 16}
    write(D / "timed.json", timed)


def load():
    return json.loads(gzip.decompress((D / "rows.json.gz").read_bytes()))


def inventory():
    from r94_panel import load as prior, W, norm

    data = prior()
    extra = read(D.parent / "r102/extra.json")
    data.update(
        train=read(W / "train.json")["train"],
        common=extra["common"],
        augmented=[r for v in extra["arms"].values() for r in v],
    )
    for p in ("data-v3/train", "data-v3/validation", "data-v3-long/train"):
        messages = [
            json.loads(x)["state"]
            for x in (ROOT / (p + ".jsonl")).read_text().splitlines()
        ]
        data[p] = [
            dict(q=m[-1]["content"], h="\n".join(t["content"] for t in m[:-1]))
            for m in messages
        ]
    rows = load()

    def pair(r):
        return norm(r["h"]), norm(r["q"])

    seen = {pair(x) for v in data.values() for x in v}
    qs = {x[1] for x in seen}
    hits = [r["id"] for r in rows if pair(r) in seen]
    unique = Counter(pair(r) for r in rows)
    write(
        D / "inventory.json",
        dict(
            prior={k: len(v) for k, v in data.items()},
            exact_states=hits,
            repeated=sum(v - 1 for v in unique.values()),
            seen_q=Counter(r["kind"] for r in rows if norm(r["q"]) in qs),
            actions=Counter(r["y"] for r in blind(rows)),
        ),
    )


def files(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def lock():
    rows = load()
    assert rows == panel()
    ans = read(D / "blind.json")
    assert len(ans["labels"]) == 720 and set(ans["labels"]) == set("RDTC")
    draft = blind(json.loads(gzip.decompress((D / "draft.json.gz").read_bytes())))
    assert (
        ans["updated"]
        == "".join(
            v
            for x, y, v in zip(draft, blind(rows), ans["labels"], strict=True)
            if x != y
        )
        and len(ans["updated"]) == 65
    )
    diffs = [
        dict(i=i + 1, id=r["id"], expected=r["y"], blind=v)
        for i, (r, v) in enumerate(zip(blind(rows), ans["labels"], strict=True))
        if v != r["y"]
    ]
    write(
        D / "review.json",
        dict(
            n=720,
            differences=diffs,
            boundary=[blind(rows)[i - 1]["id"] for i in ans["boundary"]],
        ),
    )
    paths = [
        D / k
        for k in (
            "draft.json.gz",
            "Clay.jsonl",
            "Reed.jsonl",
            "inventory.json",
            "rows.json.gz",
            "timed.json",
            "blind.json",
            "review.json",
            "design.json",
        )
    ]
    write(D / "lock.json", files(paths))


def verify():
    for f in ["design", "lock"]:
        for path, v in read(D / (f + ".json")).items():
            assert sha(ROOT / path) == v, path


if __name__ == "__main__":
    {"prepare": prepare, "inventory": inventory, "lock": lock, "verify": verify}[
        sys.argv[1]
    ]()
