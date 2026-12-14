"""Independent, synthetic updates. Placeholders never reach the model."""

import random
import json
import sys
from collections import Counter
from r113_data import ROOT, read, write, sha, files, msg, get, save, norm

D = ROOT / "reports/evidence/r132"
K = ROOT / "checkpoints/r132"
PREV = D.parent / "r122"
AUTH = ["Birch", "Coral", "Rain"]
DOM = "水族展陈 陶版印制 校园乐团 布展物流 影视字幕 山地旅舍 标本典藏 咖啡烘焙".split()
TAGS = "withdraw_a withdraw_b restore_a restore_b withdraw_g restore_g field_restore_f field_restore_g order_live order_dead quote good wrong_obj wrong_field bare live live_good no_ref two pick mixed mixed_good typo typo_good alias_a alias_b no_scope cancel_other restore_other choose_a choose_b direct".split()
Y = "RDDRDRDRDRDDRRRTTCCRRDRDRDCDRDRD"
# Last rows: missing scope, unrelated final withdrawal, unrelated restoration,
# target with evidence / other target without evidence, direct text operation.
GROUPS = dict(
    withdraw=[0, 1],
    restore=[2, 3],
    field=[0, 4],
    recover_field=[6, 7],
    order=[8, 9],
    quote=[0, 10],
    material=[11, 12, 13],
    reference=[17, 18, 19],
    live=[15, 16],
    mixed=[20, 21],
    typo=[22, 23],
    alias=[24, 25],
    selection=[29, 30],
)
ARMS = ("full", "split", "joint")
OBJECTIVES = ("ce", "pair")
SEEDS = (42, 17, 73)
MAIN = "joint-pair-42"
BASE = "R122"


def subst(t, a, f="", v=""):
    return t.replace("@", a).replace("#", f).replace("$", v)


def old_spec():
    from r73_train import RAW
    from r93_fitdata import LIVE

    for i, (line, ll) in enumerate(
        zip(RAW.splitlines(), LIVE.splitlines(), strict=True)
    ):
        sysname, u, z, f, v, _ = line.split()
        obj, ask = ll.split()
        for j in (0, 1):
            a, b = (
                (sysname + u, sysname + z)
                if not j
                else (f"竹{i + 10}号{u}", f"禾{i + 10}号{u}")
            )
            q = [
                "@的#按规定怎么定？",
                "照@的要求，#是多少？",
                "#这项，@的标准是啥？",
                "请给我@现行的#。",
            ][i % 4]
            e = [
                "@的#为$。",
                "按现行细则，@使用的#是$。",
                "关于#，@规定为$。",
                "@：#按$执行。",
            ][(i + j) % 4]
            revoke = [
                "@的#条款已作废。",
                "不再执行@关于#的规定。",
                "新通知撤回了@的#。",
                "#原规定对@已经失效。",
                "@的#停止使用。",
            ][i % 5]
            restore = [
                "@的#原要求恢复。",
                "重新执行@关于#的原规定。",
                "#按@原条款继续执行。",
                "@原来的#再次生效。",
            ][(i + j) % 4]
            g, x = [
                ("复核时段", "每月末"),
                ("签收岗位", "文印室"),
                ("存档索引", "灰册"),
                ("交接方式", "当面签收"),
            ][i % 4]
            yield [
                "fit",
                a,
                b,
                f,
                g,
                v,
                v,
                x,
                q,
                e,
                revoke,
                restore,
                f"@这次的{obj}{ask}？",
                f"甲{i + 1}组",
            ]


def rows_for(spec, source, i, train=False):
    domain, a, b, f, g, v, w, x, ask, e, rev, res, liveq, alias = spec

    def question(n, field):
        return subst(ask, n, field)

    q = question(a, f)
    ga, gb, gg = subst(e, a, f, v), subst(e, b, f, w), subst(e, a, g, x)
    ra, rb, rg = [subst(rev, n, j) for n, j in [(a, f), (b, f), (a, g)]]
    sa, sb, sg = [subst(res, n, j) for n, j in [(a, f), (b, f), (a, g)]]
    both = [ga, gb] if i % 2 else [gb, ga]
    fg = [ga, gg] if i % 2 else [gg, ga]
    revs = [ra, rb] if i % 4 < 2 else [rb, ra]
    fgrev = [ra, rg] if i % 4 < 2 else [rg, ra]
    live = subst(liveq, a)
    if train:
        ref = f"那份细则的{f}是什么？"
        two = f"有{a}和{b}，未选定。"
        pick = f"只查{a}。"
        pickb = f"选定{b}。"
        quote = f"文书示例：“{ra}”只是举例。"
        aliasline = f"{a}又名{alias}。"
        unspecified = "两项里只有一项的" + f + "已经撤销，我忘了哪项，请先确认。"
        mix = "按policy，" + q
        direct = f"把“{a}登记成功”改写成英文。"
    else:
        ref = [
            f"它的{f}要求是什么？",
            f"那一个的{f}是怎么规定的？",
            f"当时说的那项，{f}有啥要求？",
        ][i % 3]
        two = (
            f"{a}、{b}都在考虑，还没定哪一份。"
            if i % 2
            else f"我在{b}和{a}之间犹豫，暂未选择。"
        )
        pick = f"就说{a}吧。"
        pickb = f"决定了，这次看{b}。"
        quote = f"材料写作练习引用“{ra}”，仅为例句，无效力。"
        aliasline = f"下文里“{alias}”专指{a}。"
        unspecified = f"我手上的更正条只撤销了其中一家的{f}，名字看不清，需要我补充。"
        direct = f"把“{a}已登记，请等通知”译成英语。"
    if not train:
        typo = "请帮我确人，" + q
        mix = "请帮我确认 policy，" + q
        q = "请帮我确认，" + q
    else:
        typo = "帮我查吓，" + q
    eq = question(alias, f)
    # Explicitly ask for disambiguation when user has missing private information.
    ambiguous = (
        "我说的被撤销的那一项是哪家？我得补哪条信息？"
        if not train
        else "我没说清撤销的是哪份，还要我补什么？"
    )
    variants = [
        (q, both + [ra]),
        (q, both + [rb]),
        (q, both + revs + [sa]),
        (q, both + revs + [sb]),
        (q, fg + [rg]),
        (q, fg + [rg, sg, ra]),
        (q, fg + fgrev + [sa]),
        (q, fg + fgrev + [sg]),
        (q, [ga, ra, sa]),
        (q, [ga, ra, sa, ra]),
        (q, [ga, quote]),
        (q, [ga]),
        (q, [gb]),
        (q, [gg]),
        (q, []),
        (live, []),
        (live, [ga]),
        (ref, []),
        (ref, [two]),
        (ref, [two, pick]),
        (mix, []),
        (mix, [ga]),
        (typo, []),
        (typo, [ga]),
        (eq, [aliasline, ga, ra]),
        (eq, [aliasline, ga, rb]),
        (ambiguous, both + [unspecified]),
        (q, both + [ra, sa, rb]),
        (q, both + revs[::-1] + [sb]),
        (ref, [ga, two, pick]),
        (ref, [ga, two, pickb]),
        (direct, []),
    ]
    out = []
    family = f"{source}{i:03}"
    for tag, y, (question_text, lines) in zip(TAGS, Y, variants, strict=True):
        out.append(
            dict(
                id=family + "/" + tag,
                family=family,
                author=source,
                domain=domain,
                q=question_text,
                h="\n".join(lines),
                tag=tag,
                y=y,
                a=a,
                b=b,
                f=f,
                g=g,
                alias=alias,
                order=i % 4,
            )
        )
    return out


def multi(spec, i):
    _, a, b, f, g, v, w, _, q, e, rev, _, live, _ = spec
    h = [subst(e, a, f, v), subst(e, b, f, w)]
    if i % 2:
        h.reverse()
    h.append(subst(rev, b, f))
    tasks = [
        (subst(q, a, f), "D"),
        (subst(q, b, f), "R"),
        (subst(q, a, g), "R"),
        (subst(live, a), "T"),
        (subst(live, b), "T"),
        (f"请把“{a}明天开会”翻译成英语。", "D"),
        (f"我指的是其中一家，还没告诉你哪家，它的{g}怎么定？", "C"),
        (subst(q, b, g), "R"),
    ]
    random.Random(13200 + i).shuffle(tasks)
    return "\n".join(h), tasks


def training():
    rows = []
    for i, s in enumerate(old_spec()):
        for r in rows_for(s, "Fit", i, True):
            r["family"] = f"Fit{i // 2:02}"
            rows.append(r)
    old = get(PREV / "train.gz")
    assert len(old) == 6624
    return rows + old


def specs():
    out = []
    for a in AUTH:
        cases = [json.loads(x) for x in (D / (a + ".jsonl")).read_text().splitlines()]
        assert len(cases) == 72
        for i, v in enumerate(cases):
            assert (
                len(v) == 14
                and v[0] == DOM[i // 9]
                and all(x.strip() and "\n" not in x for x in v)
            ), (a, i)
            for j in range(8, 13):
                assert [v[j].count(c) for c in "@#$"] == [
                    1,
                    int(j != 12),
                    int(j == 9),
                ], (a, i, j)
            assert v[1] != v[2] and v[3] != v[4] and v[5] != v[6] and v[1] != v[13], (
                a,
                i,
            )
            out.append(v)
    return out


def panel():
    ss = specs()
    out = []
    cross = []
    eight = []
    for i, s in enumerate(ss):
        name = AUTH[i // 72]
        rows = rows_for(s, name, i % 72)
        out.extend(rows)
        alt = s.copy()
        alt[10:12] = ss[(i + 72) % 216][10:12]
        cross.extend(rows_for(alt, name, i % 72)[:4])
        h, tasks = multi(s, i)
        for j, (q, y) in enumerate(tasks):
            eight.append(
                dict(
                    id=rows[0]["family"] + f"/task{j}",
                    family=rows[0]["family"],
                    tag="eight",
                    h=h,
                    q=q,
                    y=y,
                )
            )
    return out, cross, eight


def old():
    prior = get(PREV / "panel.gz")
    replay = get(PREV / "target.gz")
    extra = [
        dict(
            family=v["family"],
            id=v["family"] + f"/target{i}",
            q=v["q"],
            h=h,
            y=y,
            tag="target",
        )
        for v in replay
        for i, (h, y) in enumerate(zip(v["h"], "RDDR", strict=True))
    ]
    return prior + get(PREV / "old.gz") + extra


def blind(rows, n):
    x = [
        r
        for i, r in enumerate(rows)
        if i // 2304 == (n + 1) % 3
        and (i // 32) % 9 in (0, 7)
        and i % 32 in (0, 1, 2, 3, 4, 7, 10, 26)
    ]
    random.Random(1234 + n).shuffle(x)
    return x


def prepare():
    rows, cross, eight = panel()
    assert len(rows) == 6912 and len(cross) == 864 and len(eight) == 1728
    prev = old()
    save(D / "panel.gz", rows + cross + eight + prev)
    check = {}
    for r in rows:
        key = (norm(r["q"]), norm(r["h"]))
        assert check.setdefault(key, r["y"]) == r["y"], r["id"]
    known = {(norm(v["q"]), norm(v["h"])) for v in get(D / "train.gz") + prev}
    known_q = {k[0] for k in known}
    write(
        D / "inventory.json",
        dict(
            n=len(rows),
            repeated=len(rows) - len(check),
            seen=[r["id"] for r in rows if (norm(r["q"]), norm(r["h"])) in known],
            seen_q=Counter(r["tag"] for r in rows if norm(r["q"]) in known_q),
            cross_unchanged=sum(
                r["h"] == rows[(i // 4) * 32 + i % 4]["h"] for i, r in enumerate(cross)
            ),
            labels=Counter(r["y"] for r in rows),
        ),
    )
    for n, name in enumerate(AUTH):
        x = blind(rows, n)
        assert len(x) == 128
        (K / (name + ".blind")).write_text(
            "".join(
                json.dumps([i + 1, r["h"], r["q"]], ensure_ascii=False) + "\n"
                for i, r in enumerate(x)
            )
        )
    timed = []
    for i in range(216):
        r = rows[32 * i + i % 32]
        timed.append(
            dict(
                id=r["id"],
                n=1,
                h=r["h"],
                qs=[r["q"]],
                state=msg(r["h"], r["q"]),
                source="single",
            )
        )
        if i % 9 in (1, 6):
            block = eight[i * 8 : i * 8 + 8]
            qs = [r["q"] for r in block]
            h = block[0]["h"]
            timed.append(
                dict(
                    id=block[0]["family"],
                    n=8,
                    h=h,
                    qs=qs,
                    state=msg(h, "\n".join(f"{j + 1}. {q}" for j, q in enumerate(qs))),
                    source="new",
                )
            )
    timed.extend(dict(v, source="old") for v in read(PREV / "timed.json") if v["n"] > 1)
    write(D / "timed.json", timed)


def lock():
    allrows = get(D / "panel.gz")
    assert allrows == sum(panel(), []) + old()
    conflicts = []
    boundary = []
    for i, s in enumerate(AUTH):
        rs = blind(allrows[:6912], i)
        a = read(D / (s + ".review.json"))
        assert len(a["labels"]) == 128 and set(a["labels"]) <= set("RDTC")
        conflicts.extend(
            [r["id"], r["y"], v]
            for r, v in zip(rs, a["labels"], strict=True)
            if r["y"] != v
        )
        boundary.extend(rs[j - 1]["id"] for j in a["boundary"])
    write(D / "review.json", dict(n=384, conflicts=conflicts, boundary=boundary))
    write(
        D / "lock.json",
        files(
            [
                D / f
                for f in (
                    "design.json",
                    "fit.json",
                    "panel.gz",
                    "review.json",
                    "timed.json",
                    "inventory.json",
                )
            ]
            + [D / (s + ext) for s in AUTH for ext in (".jsonl", ".review.json")]
        ),
    )


def verify(phase):
    for name in ["design"] + (["lock"] if phase == "eval" else []):
        for path, h in read(D / (name + ".json")).items():
            assert sha(ROOT / path) == h, path


if __name__ == "__main__":
    {
        "train": lambda: save(D / "train.gz", training()),
        "prepare": prepare,
        "lock": lock,
    }[sys.argv[1]]()
