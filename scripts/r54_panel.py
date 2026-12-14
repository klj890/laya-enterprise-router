"""Generate the frozen confirmation and paired intervention input archive."""

import gzip
import json
from collections import Counter
from r41_cases import cases, requests, flatten, display, lines, EV, ROOT, norm
from r32_quality import compare
from r52_evaluate import W, read, write, group, sha
from r53_features import select, rank

D = EV / "r62"
K = ROOT / "checkpoints/r62"
SOURCES = ("Coast", "Peak")
TAGS = ("alone", "front", "middle", "end", "delete", "replace", "near", "neutral")


def row(r, t, j):
    return dict(
        id=r["id"] + "#" + str(j),
        rid=r["id"],
        family=r["family"],
        domain=r["domain"],
        kind=r["kind"],
        width=len(r["tasks"]),
        q=t["q"],
        h="\n".join(r["frags"]),
        execution=t["execution"],
        factor=t["factor"],
        slot=t.get("slot"),
        assigned=t["sets"],
        axis=r.get("axis"),
        primary=r.get("primary", False),
        col=r.get("col"),
        row=r.get("row"),
        case=r.get("case"),
    )


def counterfactual(r):
    assert r["kind"] == "system" and r["factor"] == "valid" and r["width"] == 8
    loc = r["assigned"][0][0]
    lines = r["h"].splitlines()
    relevant = lines.pop(loc)
    unrelated = ("档案室午后整理旧书和装订册页。" * 16)[: len(relevant)]
    assert len(relevant) == len(unrelated)
    prefix = norm(r["q"])[:6]
    for tag in TAGS:
        cut = tag in ("delete", "replace")
        a = lines.copy()
        k = loc
        if tag == "alone":
            a = []
            k = 0
        elif tag in ("front", "middle", "end"):
            k = dict(front=0, middle=len(a) // 2, end=len(a))[tag]
        if not cut:
            a.insert(k, relevant)
        elif tag == "replace":
            a.insert(k, unrelated)
        if tag in ("near", "neutral"):
            a.append(
                "索引页签"
                + (prefix if tag == "near" else "浅灰色文件柜"[: len(prefix)])
                + "，不含条款。"
            )
        yield dict(
            r,
            id=r["id"] + "/" + tag,
            rid=r["rid"] + "/" + tag,
            kind=tag,
            h="\n".join(a),
            width=1,
            factor="missing" if cut else "valid",
            execution="retrieve" if cut else "direct",
            assigned=[[]] if cut else [[k]],
        )


def load_source(s):
    blocks = lines(D / (s + ".jsonl"))
    assert len({r["family"] for r in blocks}) == len(blocks) == 80
    assert all(r["family"].startswith(s + "-") for r in blocks)
    counts = Counter((r["domain"], r.get("axis")) for r in blocks)
    assert len(counts) == 20 and all(
        n == (2 if axis else 12) for (_, axis), n in counts.items()
    )
    req = list(cases(blocks, s))
    base = [
        row(r, t, j)
        for r in req
        if r["kind"] in ("system", "quad", "reverse", "sham", "recover")
        for j, t in enumerate(r["tasks"])
    ]
    assert len(base) == 2880 and len({r["id"] for r in base}) == len(base)
    assert all(
        len({r["family"] for r in g}) == 1
        for g in group(base, lambda r: norm(r["q"])).values()
    )
    ext = [
        x
        for r in base
        if r["kind"] == "system" and r["width"] == 8 and r["factor"] == "valid"
        for x in counterfactual(r)
    ]
    assert len(ext) == 384
    return base + ext, req


def project(rows, tag):
    out = []
    for r in rows:
        h = r["h"]
        if tag == "pick":
            h = select(r["q"], h)
        elif tag == "oracle":
            h = "\n".join(h.splitlines()[j] for j in r["assigned"][0])
        elif tag == "none":
            h = ""
        else:
            assert tag == "all"
        out.append(dict(r, h=h))
    return out


def locate(rows):
    out = {}
    groups = group(
        [r for r in rows if r["kind"] == "system" and r["width"] == 8],
        lambda r: r["factor"],
    )
    for f, g in groups.items():
        a = Counter(n=len(g))
        for r in g:
            ranked = rank(r["q"], r["h"])
            ref = r["assigned"][0]
            result = [ranked[0][1]] if ranked and ranked[0][0] > 0 else []
            a["hits"] += int(result == ref)
            a["first"] += int(ref == [0])
            a["expected_uniform"] += int(bool(ref)) / len(ranked)
            a["empty"] += int(not ref)
            a["no_selection"] += int(not result)
        out[f] = dict(a)
    return out


def pack(rows):
    return gzip.compress(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0
    )


def inputs():
    p = D / "panels.json.gz"
    assert sha(p) == read(D / "lock.json")["panels"]
    return json.loads(gzip.decompress(p.read_bytes()))


def build():
    old = read(W / "confirm.json")
    prev = {s: flatten(requests(s)) for s in ("train", "dev", "A", "B")}
    prev.update(old)
    data = {}
    checks = {}
    timed = []
    for s in SOURCES:
        rows, req = load_source(s)
        base = [r for r in rows if r["kind"] not in TAGS]
        comparisons = {k: compare(v, base) for k, v in prev.items()}
        disagreements = [
            v[0]["id"]
            for v in group(rows, lambda r: (r["q"], r["h"])).values()
            if len(set(r["execution"] for r in v)) > 1
        ]
        checks[s] = dict(
            overlap=comparisons, conflicts=disagreements, location=locate(base)
        )
        assert not disagreements, disagreements
        assert all(
            not v["common_families"] and not v["identical_pairs"]
            for v in comparisons.values()
        )
        data[s] = rows
        prev[s] = base
        for dom, rs in group(
            [r for r in req if r["kind"] == "system"], lambda r: r["domain"]
        ).items():
            for fam in list(group(rs, lambda r: r["family"]).values())[:2]:
                for w in [1, 2, 4, 8]:
                    u = next(t for t in fam if len(t["tasks"]) == w)
                    timed.append(
                        dict(
                            id=u["id"],
                            n=w,
                            state=display(u),
                            qs=[t["q"] for t in u["tasks"]],
                            h="\n".join(u["frags"]),
                        )
                    )
    assert len(timed) == len({r["id"] for r in timed}) == 64
    data["stress"] = [
        row(r, t, i)
        for s in ("A", "B")
        for r in requests(s)
        if r["kind"] == "pressure"
        for i, t in enumerate(r["tasks"])
    ]
    for k in ("dev", "lang"):
        data[k] = read(W / "train.json")[k]
    write(D / "hygiene.json", checks)
    write(D / "timed.json", timed)
    (D / "panels.json.gz").write_bytes(pack(data))
    files = [
        D / f
        for f in (
            "design.json",
            "fit.json",
            "Coast.jsonl",
            "Peak.jsonl",
            "timed.json",
            "hygiene.json",
        )
    ]
    files.extend(
        ROOT / "scripts" / f
        for f in (
            "r54_panel.py",
            "r62_peak.py",
            "r62_coast.py",
            "r59_predict.py",
            "r60_time.py",
        )
    )
    write(
        D / "lock.json",
        dict(
            panels=sha(D / "panels.json.gz"),
            files={str(p.relative_to(ROOT)): sha(p) for p in files},
        ),
    )
    print({k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    build()
