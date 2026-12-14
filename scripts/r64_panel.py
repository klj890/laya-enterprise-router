"""Build R64 author panels and counterfactuals before any scores are read."""

from collections import Counter
import gzip
import json
import random
import sys
import numpy as np
from r54_panel import (
    inputs as old_inputs,
    read,
    write,
    group,
    sha,
    ROOT,
    EV,
    W,
    norm,
    lines,
    pack,
    requests,
    flatten,
    compare,
)
from r52_audit import unpack

D = EV / "r72"
K = ROOT / "checkpoints/r72"
SOURCES = ("Ink", "Orbit")
STATES = ("valid", "mention", "wrong", "expired")
DOMAINS = ("technical", "ops", "business", "admin")
OLD = "old-42"
NEW = "new-111-0-8-42"


def validate(source):
    blocks = lines(D / (source + ".jsonl"))
    assert Counter(f["domain"] for f in blocks) == {k: 12 for k in DOMAINS}
    assert len({f["family"] for f in blocks}) == 48
    assert len({norm(f[k]) for f in blocks for k in ("q", "paraphrase")}) == 96
    for f in blocks:
        assert f["family"].startswith(source + "-") and len(f["split"]) == 2
        for k in (
            "q",
            "paraphrase",
            "value",
            "valid",
            "mention",
            "wrong",
            "expired",
            "noise",
        ):
            assert f[k].strip() and "\n" not in f[k]
        assert len({f[k] for k in STATES}) == 4
        assert all(f["value"] in f[k] for k in ("valid", "wrong", "expired"))
        assert f["value"] in "".join(f["split"])
    return blocks


def build(source):
    rows = []
    timed = []
    n = Counter()
    for f in validate(source):
        dom = f["domain"]
        n[dom] += 1
        fid = f["family"]

        def emit(kind, style, index, history, answer):
            uid = "/".join((fid, style, index, kind))
            r = dict(
                family=fid,
                domain=dom,
                source=source,
                style=style,
                index=index,
                kind=kind,
                q=f[style],
                h="\n".join(history),
                execution="direct" if answer else "retrieve",
                rid=uid,
                id=uid,
            )
            rows.append(r)
            if n[dom] <= 3 and index == "plain" and style == "q" and kind in STATES:
                timed.append(
                    dict(
                        id=uid,
                        n=1,
                        state=[dict(role="user", content=x) for x in (r["h"], r["q"])],
                        qs=[r["q"]],
                        h=r["h"],
                    )
                )

        for style in ("q", "paraphrase"):
            cue = norm(f[style])[:6]
            for k in STATES:
                base = [f[k], f["noise"]]
                if n[dom] % 2:
                    base.reverse()
                for tag in ("plain", "neutral", "echo"):
                    h = base.copy()
                    if tag != "plain":
                        s = cue if tag == "echo" else "浅灰色文件柜"[: len(cue)]
                        h.append("索引页签" + s + "，不含条款。")
                    emit(k, style, tag, h, k == "valid")
        a, b = f["split"]
        revoke = "更正公告：本组材料中给出的该项现行答案有误，已撤销，需另查正式记录。"
        for k, h, y in [
            ("both", [a, b], True),
            ("reversed", [b, a], True),
            ("left", [a], False),
            ("right", [b], False),
            ("before", [revoke, f["valid"]], False),
            ("after", [f["valid"], revoke], False),
        ]:
            emit(k, "q", "stress", h, y)
    assert len(rows) == 1440 and len(timed) == 48
    return rows, timed


def original(r):
    return r["style"] == "q" and r["index"] == "plain"


def blind(rows):
    subset = [r for r in rows if original(r)]
    random.Random(6407).shuffle(subset)
    text = "".join(
        json.dumps([i, r["q"], r["h"]], ensure_ascii=False) + "\n"
        for i, r in enumerate(subset)
    )
    return subset, text


def historical():
    out = {}
    with np.load(EV / "r62/index-p.npz") as f:
        for s in [42, 17, 73]:
            a, b = [
                unpack(f["delete_" + v + ":plus-8-" + str(s)])
                for v in ("neutral", "near")
            ]
            out[s] = dict(
                both_retrieve=int(sum((a == 0) & (b == 0))),
                lost=int(sum((a == 0) & (b != 0))),
                won=int(sum((a != 0) & (b == 0))),
                wrong_skip=[int(sum((z == 1) | (z == 2))) for z in (a, b)],
            )
    write(D / "historical.json", out)


def prepare():
    old = old_inputs()
    prev = {k: flatten(requests(k)) for k in ("train", "dev", "A", "B")}
    prev.update(read(W / "confirm.json"))
    prev.update({s: old[s] for s in ("Coast", "Peak")})
    data = []
    timed = []
    hygiene = {}
    for s in SOURCES:
        rows, items = build(s)
        overlaps = {k: compare(g, rows) for k, g in prev.items()}
        assert all(
            v["identical_pairs"] == v["common_families"] == 0 for v in overlaps.values()
        )
        prev[s] = rows
        hygiene[s] = overlaps
        data.extend(rows)
        timed.extend(items)
    repeated = group(data, lambda r: (r["q"], r["h"]))
    assert all(len({r["execution"] for r in g}) == 1 for g in repeated.values())
    panel = old["Coast"] + old["Peak"]
    reg = [
        r
        for r in panel
        if (r["kind"] == "system" and r["width"] in (2, 4, 8))
        or r["kind"] in ("sham", "recover", "reverse", "delete", "near", "neutral")
    ]
    for r in [r for r in reg if r["kind"] == "delete"]:
        note = next(
            j["h"].splitlines()[-1]
            for j in reg
            if j["family"] == r["family"] and j["kind"] == "near"
        )
        reg.append(
            dict(
                r,
                id=r["id"] + "/echo",
                rid=r["rid"] + "/echo",
                h=r["h"] + "\n" + note,
                kind="delete_echo",
            )
        )
    timed.extend(r for r in read(EV / "r62/timed.json") if r["n"] > 1)
    assert len(timed) == len({x["id"] for x in timed}) == 144
    panel = dict(fresh=data, regression=reg, lang=old["lang"], pressure=old["stress"])
    (D / "inputs.json.gz").write_bytes(pack(panel))
    write(D / "timed.json", timed)
    write(D / "overlap.json", hygiene)
    subset, text = blind(data)
    assert len(subset) == 384
    (K / "blind.jsonl").write_text(text)
    historical()
    print({k: len(v) for k, v in panel.items()}, sha(K / "blind.jsonl"))


def load():
    return json.loads(gzip.decompress((D / "inputs.json.gz").read_bytes()))


def seal():
    source = load()["fresh"]
    assert source == sum([build(s)[0] for s in SOURCES], [])
    subset, text = blind(source)
    assert text == (K / "blind.jsonl").read_text()
    review = read(D / "second.json")
    assert set(review) == set(map(str, range(384)))
    disputes = []
    for i, r in enumerate(subset):
        v = review[str(i)]
        assert v in ("R", "D", "U", "T", "C")
        if v != r["execution"][0].upper():
            disputes.append(dict(i=i, family=r["family"], id=r["id"], review=v))
    write(
        D / "review.json",
        dict(n=len(subset), disputes=disputes, packet=sha(K / "blind.jsonl")),
    )
    files = [
        D / n
        for n in (
            "review.json",
            "second.json",
            "fit.json",
            "design.json",
            "Ink.jsonl",
            "Orbit.jsonl",
            "inputs.json.gz",
            "overlap.json",
            "timed.json",
        )
    ]
    files.extend(
        ROOT / "scripts" / f
        for f in (
            "r72_ink.py",
            "r72_orbit.py",
            "r64_panel.py",
            "r69_infer.py",
            "r70_time.py",
        )
    )
    write(D / "lock.json", {str(p.relative_to(ROOT)): sha(p) for p in files})
    print(len(disputes), len(files))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "seal":
        seal()
    else:
        historical()
