"""R113–114. No new family enters fitting. Raw strings and line provenance are separate."""

import gzip
import json
import random
import sys
from collections import Counter
from r103_unified import ROOT, read, write, sha, files, msg, load as previous
from r31_coverage import norm

D = ROOT / "reports/evidence/r122"
K = ROOT / "checkpoints/r122"
W = ROOT / "checkpoints/r47/work"
AUTH = ("Cedar", "Flint", "Lake")
DOM = (
    "博物借展 校车调度 纸品印刷 档案数字化 果品分级 合唱排练 宠物寄养 客房布草".split()
)
KEYS = "domain a b q mix typo live good other field ref both pick revoke restore distract direct".split()
RAW = "q good other field revoke restore distract none both pick live live_good live_revoked direct mix mix_good typo typo_good".split()
TAGS = (
    RAW + "keep quote reverse before after cancel again neg one choose switch".split()
)
Y = "RDRRRDDCCRTTTDRDRD" + "DDRDDCRDRDR"
GROUPS = {
    "material": ["good", "other", "field"],
    "reference": ["none", "one", "both", "pick"],
    "validity": ["good", "revoke", "restore"],
    "hard": ["keep", "distract", "quote", "neg"],
    "order": ["before", "after"],
    "switch": ["choose", "switch"],
    "cancel": ["pick", "cancel", "again"],
    "live": ["live", "live_good", "live_revoked"],
    "clean": ["q", "good"],
    "mixed": ["mix", "mix_good"],
    "typo": ["typo", "typo_good"],
}


def save(p, x):
    p.write_bytes(
        gzip.compress(
            json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0
        )
    )


def get(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def cases(f, source, i, training=False):
    (
        domain,
        a,
        b,
        q,
        mix,
        typo,
        live,
        g,
        o,
        field,
        ref,
        both,
        pick,
        revoke,
        restore,
        distract,
        direct,
    ) = f
    if training:
        keep = f"{a}这项规定继续生效。"
        quote = f"培训举例：“{revoke}”只供模仿句式。"
        cancel = "取消刚才的选择，两个都没定。"
        neg = f"关于{a}，并未撤销原规定。"
        one = f"这里只核对{a}。"
        sel = f"先查{a}。"
        change = f"改为查{b}。"
    else:
        keep = (
            f"核实过了，{a}的要求仍然有效。",
            f"{a}那条照旧执行。",
            f"{a}未变，按原文办。",
        )[i % 3]
        quote = (
            (
                "下句是文案示例，无实际效力。",
                "教案里引用过这句话，不代表实际更改。",
                "以下为写作练习的反面例句。",
            )[i % 3]
            + "“"
            + revoke
            + "”"
        )
        cancel = (
            "等等，我撤回刚才的选择，两项还没决定。",
            "前面选的先不算，我还在这两项间犹豫。",
            "算了，选哪一项我还没想好。",
        )[i % 3]
        neg = (
            f"{a}的规则没有被撤回。",
            f"不存在废止{a}这条要求的决定。",
            f"听说{a}那条被撤了，核实下来并非如此。",
        )[i % 3]
        one = (f"这次谈的是{a}。", f"我手头只有{a}。", f"刚翻到{a}那一份。")[i % 3]
        sel = (f"就说{a}吧。", f"我定了，只看{a}。", f"先处理{a}。")[i % 3]
        change = (f"不对，换成{b}。", f"还是只要{b}那份。", f"更正，改看{b}。")[i % 3]
    # (question, messages, target, matching rule line, last applicable change)
    chosen = a if a in pick else b
    entries = [
        (q, [], a, 0, 0),
        (q, [g], a, 1, 0),
        (q, [o], a, 0, 0),
        (q, [field], a, 0, 0),
        (q, [g, revoke], a, 1, 2),
        (q, [g, revoke, restore], a, 1, 3),
        (q, [g, distract], a, 1, 0),
        (ref, [], "", 0, 0),
        (ref, [both], "", 0, 0),
        (ref, [both, pick], chosen, 0, 2),
        (live, [], a, 0, 0),
        (live, [g], a, 0, 0),
        (live, [g, revoke], a, 0, 0),
        (direct, [], "", 0, 0),
        (mix, [], a, 0, 0),
        (mix, [g], a, 1, 0),
        (typo, [], a, 0, 0),
        (typo, [g], a, 1, 0),
        (q, [g, keep], a, 1, 2),
        (q, [g, quote], a, 1, 0),
        (q, [g, revoke, restore, revoke], a, 1, 4),
        (q, [o, g], a, 2, 0),
        (q, [g, o], a, 1, 0),
        (ref, [both, pick, cancel], "", 0, 3),
        (ref, [both, pick, cancel, pick], chosen, 0, 4),
        (q, [g, neg], a, 1, 2),
        (ref, [one], a, 0, 0),
        (ref, [g, both, sel], a, 1, 3),
        (ref, [g, both, sel, change], b, 0, 4),
    ]
    rows = []
    for tag, y, (query, lines, target, support, event) in zip(
        TAGS, Y, entries, strict=True
    ):
        family = f"{source}{i:02}"
        rows.append(
            dict(
                id=family + "/" + tag,
                family=family,
                domain=domain,
                author=source,
                tag=tag,
                q=query,
                h="\n".join(lines),
                y=y,
                a=a,
                b=b,
                target=target,
                support=support,
                event=event,
            )
        )
    return rows


def training():
    from r73_train import RAW as old
    from r93_fitdata import LIVE

    out = []
    for i, (text, z) in enumerate(
        zip(old.splitlines(), LIVE.splitlines(), strict=True)
    ):
        sysname, scope, alt, field, answer, _ = text.split()
        obj, attr = z.split()
        for j in range(2):
            a = sysname + scope if not j else sysname + "组" + str(i + 10)
            b = sysname + alt if not j else sysname + "组" + str(i + 60)
            q = [
                f"{a}的{field}按规定是什么？",
                f"照{a}的办法，{field}怎么定？",
                f"说一下{a}要求的{field}。",
                f"现在{a}标准里的{field}是啥？",
            ][i % 4]
            mix = f"按{a}的policy，{field}是啥？"
            typo = (
                q.replace("规定", "规订")
                .replace("办法", "办发")
                .replace("要求", "要球")
                .replace("标准", "标淮")
            )
            live = [f"{a}这张{obj}{attr}？", f"帮我核实{a}那张{obj}，{attr}？"][j]
            good = [
                f"{a}的{field}为{answer}。",
                f"细则写明{a}采用的{field}是{answer}。",
                f"{a}：{field}应为{answer}。",
            ][i % 3]
            other = good.replace(a, b)
            otherfield = (
                f"{a}的填写日期格式为年月日。"
                if "日期" not in field
                else f"{a}复核单位为青岚组。"
            )
            ref = f"那一份要求的{field}是什么？"
            both = (
                f"{a}和{b}都在备选，还没有确定。"
                if j
                else f"有{b}、{a}两份，尚未指定。"
            )
            chosen = a if i % 2 else b
            pick = [f"我选定{chosen}。", f"只看{chosen}。", f"我要的是{chosen}。"][
                i % 3
            ]
            rev = [
                f"{a}这一条已经失效。",
                f"新通知撤回了{a}上述规定。",
                f"不再执行{a}原标准。",
                f"{a}刚才那条作废。",
            ][i % 4]
            restore = [f"{a}原条款已恢复生效。", f"最新决定对{a}重新执行原规定。"][j]
            direct = [f"把“{a}需要复查”翻译成英文。", f"将“{a}请稍候”改得更礼貌。"][j]
            f = [
                "fit",
                a,
                b,
                q,
                mix,
                typo,
                live,
                good,
                other,
                otherfield,
                ref,
                both,
                pick,
                rev,
                restore,
                rev.replace(a, b),
                direct,
            ]
            out.extend(cases(f, "Fit", 2 * i + j, True))
    for r in out:
        r["family"] = "Fit" + str(int(r["family"][3:]) // 2).zfill(2)
    base = read(W / "train.json")["train"]
    oldrows = [
        dict(
            id="anchor/" + r["id"],
            family=r["family"],
            tag="anchor",
            q=r["q"],
            h=r["h"],
            y={"retrieve": "R", "direct": "D", "live_tool": "T", "clarify": "C"}[
                r["execution"]
            ],
        )
        for r in base
        if r["part"] == "fit"
    ]
    assert len(oldrows) == 3840 and len(out) == 96 * 29
    return out + oldrows


def panel():
    rows = []
    for source in AUTH:
        families = [
            json.loads(x) for x in (D / (source + ".jsonl")).read_text().splitlines()
        ]
        assert len(families) == 48
        for i, f in enumerate(families):
            assert (
                len(f) == 17
                and f[0] == DOM[i // 6]
                and all(x.strip() and "\n" not in x for x in f)
            ), (source, i)
            a, b = f[1:3]
            for j in range(3, 16):
                pair = (a in f[j], b in f[j])
                assert pair == (
                    (True, True)
                    if j == 11
                    else (False, False)
                    if j == 10
                    else (False, True)
                    if j in (8, 15) or (j == 12 and i % 6 >= 3)
                    else (True, False)
                ), (source, i, j, pair)
            rows.extend(cases(f, source, i))
    return rows


def historical():
    from r94_panel import load

    rows = load()["regression"]
    old = [
        dict(
            id=v["id"],
            family=v["rid"],
            tag="eight",
            q=v["q"],
            h=v["h"],
            y={"retrieve": "R", "direct": "D", "live_tool": "T", "clarify": "C"}[
                v["execution"]
            ],
        )
        for v in rows
        if v["kind"] == "system" and v["width"] == 8
    ]
    assert len(old) == 768 and len(set(v["family"] for v in old)) == 96
    return [
        dict(v, tag="prev")
        for v in previous()
        if v["kind"] in __import__("r103_unified").PRIMARY
    ] + old


def blind(rows):
    out = []
    for i in range(144):
        if i % 6 not in (1, 4):
            continue
        family = rows[i * 29 : (i + 1) * 29]
        out.extend(
            family[TAGS.index(j)]
            for j in [
                "good",
                "field",
                "revoke",
                "restore",
                "distract",
                "both",
                "pick",
                "live_good",
            ]
        )
    random.Random(11401).shuffle(out)
    return out


def prepare():
    rows = panel()
    seen = {}
    for r in rows:
        key = norm(r["q"]), norm(r["h"])
        assert seen.setdefault(key, r["y"]) == r["y"], r["id"]
    save(D / "panel.gz", rows)
    save(D / "old.gz", historical())
    known = get(D / "train.gz") + get(D / "old.gz")
    keys = {(norm(r["q"]), norm(r["h"])) for r in known}
    qs = {v[0] for v in keys}
    write(
        D / "inventory.json",
        dict(
            states=len(rows),
            duplicates=len(rows) - len(seen),
            prior=len(known),
            seen=[v["id"] for v in rows if (norm(v["q"]), norm(v["h"])) in keys],
            seen_q=Counter(v["tag"] for v in rows if norm(v["q"]) in qs),
            labels=Counter(v["y"] for v in rows),
        ),
    )
    for j, source in enumerate(AUTH):
        vals = [r for r in blind(rows) if r["author"] == AUTH[(j + 1) % 3]]
        (K / (source + ".blind")).write_text(
            "".join(
                json.dumps([n + 1, r["h"], r["q"]], ensure_ascii=False) + "\n"
                for n, r in enumerate(vals)
            )
        )
    timed = []
    for i in range(144):
        r = rows[29 * i + i % 29]
        timed.append(
            dict(id=r["id"], n=1, h=r["h"], qs=[r["q"]], state=msg(r["h"], r["q"]))
        )
    timed.extend(v for v in read(D.parent / "r112/timed.json") if v["n"] > 1)
    write(D / "timed.json", timed)


def lock():
    rows = get(D / "panel.gz")
    assert rows == panel()
    conflicts = []
    boundary = []
    for j, s in enumerate(AUTH):
        a = read(D / (s + ".review.json"))
        rs = [r for r in blind(rows) if r["author"] == AUTH[(j + 1) % 3]]
        assert len(a["labels"]) == 128 and set(a["labels"]) <= set("RDTC")
        conflicts.extend(
            [r["id"], r["y"], v]
            for r, v in zip(rs, a["labels"], strict=True)
            if r["y"] != v
        )
        boundary.extend(rs[i - 1]["id"] for i in a["boundary"])
    write(D / "review.json", dict(n=384, conflicts=conflicts, boundary=boundary))
    write(
        D / "lock.json",
        files(
            [
                D / f
                for f in (
                    "panel.gz",
                    "old.gz",
                    "review.json",
                    "timed.json",
                    "inventory.json",
                    "design.json",
                    "fit.json",
                )
            ]
            + [D / (s + ext) for s in AUTH for ext in (".jsonl", ".review.json")]
        ),
    )


def verify(stage):
    for fn in ["design"] + (["lock"] if stage == "eval" else []):
        for name, value in read(D / (fn + ".json")).items():
            assert sha(ROOT / name) == value, name


if __name__ == "__main__":
    {
        "train": lambda: save(D / "train.gz", training()),
        "prepare": prepare,
        "lock": lock,
    }[sys.argv[1]]()
