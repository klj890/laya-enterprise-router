"""Independent arithmetic check, paired effects and reproducible appendix."""

from itertools import product
from math import comb
from statistics import mean
import numpy as np
from r73_train import D, ROOT, OLD, NEW, read, write
from r74_panel import load, blind, sha
from r52_evaluate import SEEDS


def audit(data, summary):
    for n in ("design", "lock"):
        for path, h in read(D / (n + ".json")).items():
            assert sha(ROOT / path) == h
    assert read(D / "review.json")["disputes"] == []
    from hashlib import sha256

    assert sha256(blind()[0].encode()).hexdigest() == read(D / "review.json")["packet"]
    index = {r["id"]: i for i, r in enumerate(data["primary"])}
    assert len(index) == 1440
    names = sorted({r["family"] for r in data["primary"]})
    assert len(names) == 48
    pairs = read(D / "paired.json")
    with np.load(D / "primary-p.npz") as p:
        assert set(summary) == set(p.files)
        blocks = {}
        for k in p.files:
            pr = p[k]
            t = []
            for r, d, live, c in pr:
                t.append(
                    0
                    if r >= max(d + live, c)
                    else 3
                    if c > d + live
                    else 1
                    if d >= live
                    else 2
                )
            cells = {}
            for f in names:
                cells[f] = np.array(
                    [
                        [
                            t[index[f + "/" + q + "/" + h]]
                            for h in ("valid", "mention", "wrong", "expired")
                        ]
                        for q in ("s0", "s1", "l0", "l1")
                    ]
                )
            x = np.array(list(cells.values()))
            a = np.all(x[:, :, 1] == [0, 0, 2, 2], axis=1)
            b = np.all(x[:, 1, :] == [1, 0, 0, 0], axis=1)
            m = summary[k]["primary"]
            blocks[k] = {"A": a, "B": b}
            assert (a.sum(), b.sum()) == (m["A"], m["B"])
            assert (x[:, :2] == 2).sum() == m["false_tool"] and (
                x[:, 2:] == 2
            ).sum() == m["live"]
            keep = [f not in read(D / "boundaries.json").values() for f in names]
            assert (
                sum(keep) == 44
                and a[keep].sum() == m["sensitivity"]["A"]
                and b[keep].sum() == m["sensitivity"]["B"]
            )
        for seed in SEEDS:
            for endpoint in ("A", "B"):
                a, b = [blocks[k[:-2] + str(seed)][endpoint] for k in (OLD, NEW)]
                w = int((b & ~a).sum())
                losses = int((a & ~b).sum())
                pval = min(
                    1,
                    sum(comb(w + losses, i) for i in range(min(w, losses) + 1))
                    * 2 ** (1 - w - losses),
                )
                recorded = pairs[str(seed)]["primary_" + endpoint]
                assert (w, losses, pval) == (
                    recorded["won"],
                    recorded["lost"],
                    recorded["p"],
                )
    replay = {}
    for part in ("fresh", "lang", "pressure", "regression"):
        with (
            np.load(D / (part + "-p.npz")) as new,
            np.load(D.parent / "r72" / (part + "-p.npz")) as old,
        ):

            def actions(x):
                r, d, t, c = x.T
                return np.where(
                    r >= np.maximum(d + t, c),
                    0,
                    np.where(c > d + t, 3, np.where(d >= t, 1, 2)),
                )

            replay[part] = [
                int(
                    np.sum(
                        actions(new[OLD[:-2] + str(s)])
                        != actions(old[f"new-111-0-8-{s}"])
                    )
                )
                for s in SEEDS
            ]
    assert not any(sum(v) for v in replay.values())
    totals = {n: len(v) for n, v in data.items()}
    check = read(D / "timing.json")
    assert len(check["trials"]) == 8
    hot = [r for t in check["trials"] for r in t["hot"]]
    assert all(len(t["warm"]) == 5 and len(t["hot"]) == 240 for t in check["trials"])
    assert all(r["calls"] == 1 and r["aligned"] for r in hot)
    write(
        D / "replay.json",
        dict(
            arms=len(summary),
            rows=totals,
            main_predictions=sum(totals.values()) * len(summary),
            posthoc_id=33 * 768,
            posthoc_channels=96 * 768,
            hot=len(hot),
            old_action_differences=replay,
            primary_and_sensitivity_verified=True,
        ),
    )


def line(k, d):
    z = d["primary"]
    reg = d["reg"]
    return [
        k,
        *[
            z[t]
            for t in (
                "A",
                "B",
                "s0",
                "full",
                "false_tool",
                "live",
                "static",
                "false_skip",
                "mixed",
                "correct3",
            )
        ],
        reg["tool"],
        reg["factor"]["ambiguous"],
        reg["buckets"]["8"][2],
        reg["exact"],
    ]


def main():
    a = read(D / "summary.json")
    audit(load(), a)
    rows = [
        "# R82　全部路径与机制诊断",
        "",
        "[研究报告](r73-r82-cross.md) · [配对区间](evidence/r82/paired.json) · [完整统计](evidence/r82/summary.json) · [计时原始记录](evidence/r82/timing.json)",
        "",
    ]

    def tab(title, header, items):
        rows.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(header.split()) + "|",
                "|" + "---|" * len(header.split()),
            ]
        )
        for item in items:
            assert len(header.split()) == len(item)
            rows.append(
                "|"
                + "|".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in item)
                + "|"
            )
        rows.append("")

    header = "路径 A B 无词四态 十六项 误工具 动态 静态 误跳 混写四态 三路 旧工具 旧澄清 旧逐项 旧整题"
    rows.append(
        "A、B、无词四态、十六项全对和混写四态各 48 族。静态、动态、静态误工具各 384 项，应检索误跳 288 项，三路 768 项。旧指标依次为 96、192、768、96。误工具和误跳越低越好。"
    )
    rows.append("")
    tab("固定预算，按配置列全三个种子", header, [line(k, a[k]) for k in sorted(a)])
    effects = {}

    def delta(label, pairs):
        diff = [
            [b - a0 for a0, b in zip(line(x, a[x])[1:], line(y, a[y])[1:], strict=True)]
            for x, y in pairs
        ]
        effects[label] = dict(
            n=len(diff),
            change=list(map(mean, zip(*diff))),
            by_pair=list(zip(pairs, diff)),
        )

    def keys(arm, cue, bind, s):
        return f"{arm}-{cue}-{bind}-{s}"

    for start, end in [("base", "repeat"), ("repeat", "cross")]:
        for cue in ["keep", "inter", "mask"]:
            delta(
                start + "→" + end + "." + cue,
                [
                    (keys(start, cue, b, s), keys(end, cue, b, s))
                    for b, s in product(("plain", "bind"), SEEDS)
                ],
            )
    for arm in ("base", "repeat", "cross"):
        delta(
            arm + ".plain→bind",
            [
                (keys(arm, c, "plain", s), keys(arm, c, "bind", s))
                for c, s in product(("keep", "inter", "mask"), SEEDS)
            ],
        )
    write(D / "effects.json", effects)
    rows.extend(
        [
            "同一配置仅切换标出的因素，列出计数平均变化。每个语料差比较 6 对，绑定差比较 9 对。共享家族与种子，不能看作独立重复。",
            "",
        ]
    )
    tab("探索性配对均值", header, [[k, *r["change"]] for k, r in effects.items()])
    items = []
    for k, v in read(D / "latency.json").items():
        for r in v:
            for w in ("1", "2", "4", "8"):
                m = r[w]
                items.append(
                    [
                        k,
                        r["rep"] + 1,
                        w,
                        m["n"],
                        r["first"],
                        *m["ms"],
                        m["qps"],
                        m["correct"],
                        m["failed"],
                        m["drift"],
                        m["calls_wrong"],
                    ]
                )
    tab(
        "每遍首题与热请求，毫秒。首题为该遍共用",
        "路径 遍 项数 n 首题 P50 P95 P99 请求每秒 整题对 拆分错 动作差 调用错",
        items,
    )
    tab(
        "事后会话标记，各 768 项",
        "前缀与模型 静态误调 动态正确 A B 相对原问动作差 相对纯字母动作差",
        [
            [k, *[v[j] for j in ("false_tool", "live", "A", "B", "diff", "vs_latin")]]
            for k, v in read(D / "id.json").items()
        ],
    )
    tab(
        "事后输入块分解，单位为静态误调次数",
        "前缀与模型 纯字母 字母数字 问题编码 其他词面 时间交互",
        [
            [k, v["counts"]["000"], v["counts"]["111"], *v["phi"]]
            for k, v in read(D / "channels.json").items()
        ],
    )
    (ROOT / "reports/r82-tables.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
