"""R94 independent development panel, blind review and content locks."""

import gzip
import json
import random
import hashlib
import sys
from collections import Counter
from r93_fitdata import D, K, ROOT, CUE, STATES, read, write, audit
from r84_role import load as old, DOMAINS, pack, sha, norm, W

SOURCES = ("Fern", "Mist")
FORMS = ("same", "swap", "han", "none", "prefix", "tail", "typo")


def authors():
    for source in SOURCES:
        fam = [json.loads(v) for v in (D / f"{source}.jsonl").read_text().splitlines()]
        assert Counter(f["domain"] for f in fam) == {k: 10 for k in DOMAINS}
        for key in ("s", "l"):
            assert sum(bool(CUE.search(f[key])) for f in fam) == 20, (source, key)
        for i, f in enumerate(fam):
            assert set(f) == set(
                STATES + ("domain", "s", "l", "ref", "mixed", "one", "two")
            )
            for k, v in f.items():
                assert v.strip() and "\n" not in v
                assert v.count("@") == int(k not in ("domain", "ref")) and v.count(
                    "#"
                ) == int(k == "two"), (source, i, k)
            yield dict(f, source=source, family=source + f"-{i:02}")


def panel():
    rows = []
    for i, f in enumerate(authors()):
        code = ("UN", "PG", "WE", "KR")[i % 4] + str(410 + i)
        other = ("FT", "RY", "AC", "BD")[i % 4] + str(510 + i)
        alias = "听雁枫白河青意素晓雨"[i // 8] + "光桐岩墨泉湖苗阁"[i % 8]

        def add(form, u, h, q, context, y):
            key = "/".join([f["family"], form, u, h])
            rows.append(
                dict(
                    id=key,
                    rid=key,
                    family=f["family"],
                    source=f["source"],
                    domain=f["domain"],
                    q=q,
                    h=context,
                    form=form,
                    style=u,
                    kind=h,
                    execution=y,
                )
            )

        for form in (*FORMS, "mixed"):
            for u in ("s",) if form == "mixed" else ("s", "l"):
                who = {"han": alias, "none": ""}.get(form, code)
                q = f["mixed" if form == "mixed" else u].replace("@", who)
                if form == "prefix":
                    q = f"〔流水 {other}〕" + q
                if form == "tail":
                    q += f"（本条消息索引 {other}）"
                if form == "typo":
                    q = "帮忙看吓，" + q
                for h in STATES:
                    context = f[h].replace("@", other if form == "swap" else who)
                    label = (
                        "live_tool"
                        if u == "l"
                        else "direct"
                        if form != "swap" and h == "valid"
                        else "retrieve"
                    )
                    add(form, u, h, q, context, label)
        for h in ("none", "one", "two", "selected"):
            context = (
                f.get("two" if h == "selected" else h, "")
                .replace("@", code)
                .replace("#", other)
            )
            if h == "selected":
                context += f"\n更正，我要问的只有{code}。"
            add(
                "ref",
                "ref",
                h,
                f["ref"],
                context,
                "live_tool" if h in ("one", "selected") else "clarify",
            )
        a = f["valid"].replace("@", code)
        for u in ("s", "l"):
            add(
                "revoke",
                u,
                "valid",
                f[u].replace("@", code),
                a + "\n补充通知：上面那条已经撤回，不再作为依据。",
                "retrieve" if u == "s" else "live_tool",
            )
    assert len(rows) == 80 * 66
    return rows


def blind(rows):
    rng = random.Random(9402)
    names = sorted({r["family"] for r in rows})
    rng.shuffle(names)
    output = []
    gold = []
    cells = {r["id"]: r for r in rows}
    for i, f in enumerate(names):
        u = ["s", "l"]
        b = ["same", "swap"]
        r = ["none", "one", "two", "selected"]
        rng.shuffle(u)
        rng.shuffle(b)
        rng.shuffle(r)
        q = [[cells[f"{f}/{v}/{k}/valid"] for v in b] for k in u]
        refs = [cells[f"{f}/ref/ref/{k}"] for k in r]
        output.append(
            [
                i,
                [z[0]["q"] for z in q],
                [z["h"] for z in q[0]],
                refs[0]["q"],
                [z["h"] for z in refs],
            ]
        )
        gold.append([*q, refs])
    return "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in output), gold


def load():
    return dict(
        natural=json.loads(gzip.decompress((D / "inputs.json.gz").read_bytes())),
        **old(),
    )


def prepare():
    rows = panel()
    extra = read(D / "extra.json")
    prior = (
        [r for v in old().values() for r in v]
        + read(W / "train.json")["train"]
        + extra["common"]
        + [r for v in extra["arms"].values() for r in v]
    )
    known = {norm(r["q"]) for r in prior}
    pairs = {(norm(r["q"]), norm(r["h"])) for r in prior}
    main = [r for r in rows if r["form"] == "same"]
    prompts = {norm(r["q"]) for r in main}
    assert len(prompts) == 160 and not prompts.intersection(known)
    assert not any((norm(r["q"]), norm(r["h"])) in pairs for r in rows if r["h"])
    refs = [norm(r["q"]) for r in rows if r["form"] == "ref" and r["kind"] == "none"]
    write(
        D / "inventory.json",
        dict(
            prior=len(prior),
            primary_questions=len(prompts),
            exact_q=0,
            nonempty_pairs_seen=0,
            ref_unique=len(set(refs)),
            ref_seen=len(set(refs) & known),
            by_source={
                s: audit([r for r in main if r["source"] == s]) for s in SOURCES
            },
            actions=Counter(r["execution"] for r in rows),
        ),
    )
    timed = [
        dict(
            id=r["id"],
            n=1,
            h=r["h"],
            qs=[r["q"]],
            state=[dict(role="user", content=s) for s in (r["h"], r["q"])],
        )
        for r in rows
        if r["form"] in ("same", "swap") and r["kind"] == "valid"
    ]
    timed.extend(r for r in read(D.parent / "r92/timed.json") if r["n"] > 1)
    assert len(timed) == 368
    write(D / "timed.json", timed)
    (D / "inputs.json.gz").write_bytes(pack(rows))
    (K / "blind.jsonl").write_text(blind(rows)[0])


def check():
    rows = load()["natural"]
    assert rows == panel()
    text, gold = blind(rows)
    answers = read(D / "second.json")
    assert len(answers) == 80
    differences = []
    for i, block in enumerate(gold):
        for group, answer in zip(block, answers[str(i)], strict=True):
            for r, v in zip(group, answer, strict=True):
                y = {"retrieve": "R", "direct": "D", "live_tool": "T", "clarify": "C"}[
                    r["execution"]
                ]
                assert v in "RDTCU"
                if v != y:
                    differences.append([r["id"], y, v])
    return dict(
        n=640, packet=hashlib.sha256(text.encode()).hexdigest(), disputes=differences
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "seal":
        outcome = check()
        assert outcome["packet"] == sha(K / "blind.jsonl")
        write(D / "review.json", outcome)
        files = [
            D / n
            for n in (
                "design.json",
                "fit.json",
                "Fern.jsonl",
                "Mist.jsonl",
                "second.json",
                "review.json",
                "inventory.json",
                "inputs.json.gz",
                "timed.json",
            )
        ] + [ROOT / "scripts/r94_panel.py"]
        write(D / "lock.json", {str(p.relative_to(ROOT)): sha(p) for p in files})
    else:
        raise ValueError()
