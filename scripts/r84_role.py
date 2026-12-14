"""Blind family packets, old development pilot and input locks. No fitting."""

from collections import Counter
import gzip
import random
import json
import sys
import numpy as np
from r73_train import QUESTIONS, STATES, ROOT, read, write, W, CUE
from r74_panel import load as previous, DOMAINS, pack, sha, norm
from r52_audit import unpack

D = ROOT / "reports/evidence/r92"
K = ROOT / "checkpoints/r92"
OLD = "cross-inter-bind-42"
NEW = "consistent-split-restore-42"
SOURCES = ("Ash", "Bay")
FORMS = ("bare", "header", "tail", "han", "swap")


def pilot():
    p = D.parent / "r82/id-p.npz"
    assert sha(p) == read(p.parent / "id-run.json")["hash"]
    counts = []
    with np.load(p) as f:
        for seed in (42, 17, 73):
            t = [
                (
                    unpack(f[f"{tag}/cross-inter-bind-{seed}"]).reshape(48, 4, 4)[
                        :, :, 1
                    ]
                    == [0, 0, 2, 2]
                ).all(1)
                for tag in ("original", "code")
            ]
            counts.append(int(sum(t[0] != t[1])))
    return dict(
        discordant=counts,
        n_approx=int(np.ceil(2.802**2 * counts[0] / 48 / 0.25**2)),
        n=64,
    )


def authors():
    for s in SOURCES:
        data = [
            json.loads(line) for line in (D / (s + ".jsonl")).read_text().splitlines()
        ]
        assert Counter(f["domain"] for f in data) == {d: 8 for d in DOMAINS}
        for i, f in enumerate(data):
            assert set(f) == set(QUESTIONS + STATES + ("ref", "one", "two", "domain"))
            for j, k in enumerate(QUESTIONS):
                assert bool(CUE.search(f[k])) == bool(j % 2), (s, i, k)
            for k, v in f.items():
                assert v.strip() and "\n" not in v
                assert v.count("@") == int(k not in ("ref", "domain")) and v.count(
                    "#"
                ) == int(k == "two"), (s, i, k)
            yield dict(f, source=s, family=f"{s}-{i:02}")


def panel():
    out = []
    for i, f in enumerate(authors()):
        token = ("DX", "VK", "QN", "BR")[i % 4] + str(100 + i)
        second = ("EG", "CS", "HZ", "LU")[i % 4] + str(800 + i)
        han = "青霜云泽白岭新雨"[i // 8] + "松果荷帆玉路舟桐"[i % 8]

        def add(form, qid, hid, q, h, y):
            key = "/".join([f["family"], form, qid, hid])
            out.append(
                dict(
                    id=key,
                    rid=key,
                    family=f["family"],
                    source=f["source"],
                    domain=f["domain"],
                    q=q,
                    h=h,
                    form=form,
                    style=qid,
                    kind=hid,
                    execution=y,
                )
            )

        for form in FORMS:
            for u in QUESTIONS:
                code = han if form == "han" else token
                q = f[u].replace("@", code)
                if form == "header":
                    q = (
                        "会话标记【" + token + "】 "
                        if i % 2
                        else "会话编号[" + token + "] "
                    ) + q
                if form == "tail":
                    q += " （对话流水号 " + token + "）"
                for v in STATES:
                    h = f[v].replace("@", second if form == "swap" else code)
                    y = (
                        "live_tool"
                        if u.startswith("l")
                        else "direct"
                        if v == "valid" and form != "swap"
                        else "retrieve"
                    )
                    add(form, u, v, q, h, y)
        for v in ("none", "one", "two"):
            h = f.get(v, "").replace("@", token).replace("#", second)
            add("ref", "ref", v, f["ref"], h, "live_tool" if v == "one" else "clarify")
    assert len(out) == 64 * 83
    return out


def blind(rows):
    rng = random.Random(8421)
    families = sorted({r["family"] for r in rows})
    rng.shuffle(families)
    blocks = []
    answers = []
    for i, f in enumerate(families):
        group = [r for r in rows if r["family"] == f]
        cells = {(r["form"], r["style"], r["kind"]): r for r in group}
        qs = list(QUESTIONS)
        rng.shuffle(qs)
        hs = [("bare", "mention"), ("bare", "valid"), ("swap", "valid")]
        rng.shuffle(hs)
        refs = ["one", "two", "none"]
        rng.shuffle(refs)
        seq = [[cells[x, u, h] for x, h in hs] for u in qs] + [
            [cells["ref", "ref", h] for h in refs]
        ]
        blocks.append(
            [
                i,
                [g[0]["q"] for g in seq[:4]],
                [r["h"] for r in seq[0]],
                seq[-1][0]["q"],
                [r["h"] for r in seq[4]],
            ]
        )
        answers.append(seq)
    return "".join(json.dumps(b, ensure_ascii=False) + "\n" for b in blocks), answers


def prepare():
    rows = panel()
    data = previous()
    qs = {norm(r["q"]) for r in rows if r["style"] != "ref"}
    prior = (
        [r for v in data.values() for r in v]
        + read(W / "train.json")["train"]
        + [r for v in read(D / "extra.json").values() for r in v]
    )
    assert not qs.intersection(norm(r["q"]) for r in prior)
    assert len(qs) == 64 * 4 * 4
    pairs = {(norm(r["q"]), norm(r["h"])) for r in rows if r["h"]}
    assert not pairs.intersection((norm(r["q"]), norm(r["h"])) for r in prior)
    refer = [norm(r["q"]) for r in rows if r["kind"] == "none"]
    write(
        D / "overlap.json",
        dict(
            prior=len(prior),
            distinct_main_q=len(qs),
            prior_exact_main_q=0,
            prior_full_nonempty=0,
            ref_unique=len(set(refer)),
            ref_seen=len(set(refer).intersection(norm(r["q"]) for r in prior)),
            labels=Counter(r["execution"] for r in rows),
        ),
    )
    timed = [
        dict(
            id=r["id"],
            n=1,
            h=r["h"],
            qs=[r["q"]],
            state=[dict(role="user", content=s) for s in [r["h"], r["q"]]],
        )
        for r in rows
        if r["form"] == "header" and r["kind"] == "mention"
    ]
    timed.extend(r for r in read(D.parent / "r82/timed.json") if r["n"] > 1)
    assert len(timed) == 304
    write(D / "timed.json", timed)
    (D / "inputs.json.gz").write_bytes(pack(rows))
    (K / "blind.jsonl").write_text(blind(rows)[0])


def load():
    return dict(
        role=json.loads(gzip.decompress((D / "inputs.json.gz").read_bytes())),
        **previous(),
    )


def check():
    rows = load()["role"]
    assert rows == panel()
    text, answers = blind(rows)
    second = read(D / "second.json")
    assert len(second) == 64
    disputes = []
    for i, seq in enumerate(answers):
        preds = second[str(i)]
        assert len(preds) == 5
        for group, labels in zip(seq, preds, strict=True):
            for r, y in zip(group, labels, strict=True):
                assert y in "RTDCU"
                gold = (
                    r["execution"][0].upper() if r["execution"] != "live_tool" else "T"
                )
                if y != gold:
                    disputes.append([r["id"], y, gold])
    import hashlib

    return dict(
        packet=hashlib.sha256(text.encode()).hexdigest(), n=960, disputes=disputes
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "seal":
        result = check()
        assert result["packet"] == sha(K / "blind.jsonl")
        write(D / "review.json", result)
        files = [
            D / n
            for n in (
                "design.json",
                "fit.json",
                "Ash.jsonl",
                "Bay.jsonl",
                "second.json",
                "boundaries.json",
                "review.json",
                "inputs.json.gz",
                "timed.json",
                "overlap.json",
            )
        ]
        files.append(ROOT / "scripts/r84_role.py")
        write(D / "lock.json", {str(p.relative_to(ROOT)): sha(p) for p in files})
    else:
        raise ValueError()
