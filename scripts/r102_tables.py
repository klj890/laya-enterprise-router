"""All fixed-head paths and matched factorial contrasts."""

from itertools import product
from statistics import mean
from r93_fitdata import D, ROOT, read, write
from r52_evaluate import SEEDS


def vector(x):
    z = x["natural"]
    return [
        *[
            z[k]
            for k in (
                "A",
                "B",
                "AB",
                "ref",
                "same_material",
                "same_static",
                "same_live",
                "same_valid",
                "same_tool",
                "same_false_direct",
                "swap_live",
                "resolve",
                "revoke",
                "mixed",
            )
        ],
        x["role"]["bare_material"],
        x["reg"]["tool"],
        x["reg"]["factor"]["ambiguous"],
        x["reg"]["buckets"]["8"][2],
        x["reg"]["exact"],
    ]


def main():
    summary = read(D / "summary.json")
    lines = [
        "# 第 102 轮　固定结构训练与全路径计时",
        "",
        "[主报告](r93-r102-natural.md) · [逐臂统计](evidence/r102/summary.json) · [差值](evidence/r102/effects.json) · [配对](evidence/r102/paired.json)",
        "",
    ]

    def table(title, header, items):
        lines.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(header.split()) + "|",
                "|" + "---|" * len(header.split()),
            ]
        )
        for row in items:
            assert len(row) == len(header.split())
            lines.append(
                "|"
                + "|".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in row)
                + "|"
            )
        lines.append("")

    header = "路径 A B AB 指代 四态 静态 动态 足够 误工具 错直接 异号动态 选定双对 撤销双对 混写 R92四态 旧工具 旧澄清 旧逐项 旧整题"
    lines.extend(
        [
            "A、B、AB、指代、四态、足够、选定和撤销双对分母各 80。静态、动态、静态误工具、异号动态和混写各 320，应检索错误直接为 240。末五项分母为 64、96、192、768、96。误工具与错直接越低越好。",
            "",
        ]
    )
    table(
        "48 个新头及 3 个历史头",
        header,
        [[k, *vector(v)] for k, v in sorted(summary.items())],
    )
    effects = {}
    axes = [
        ("tagged", "natural"),
        ("same", "cross"),
        ("free", "inv"),
        ("ce", "flip"),
        tuple(map(str, SEEDS)),
    ]
    for axis, (before, after) in enumerate(axes[:4]):
        pairs = []
        for ks in product(*axes):
            if ks[axis] != before:
                continue
            other = list(ks)
            other[axis] = after
            left, right = "-".join(ks), "-".join(other)
            pairs.append(
                [
                    left,
                    right,
                    [
                        b - a
                        for a, b in zip(
                            vector(summary[left]), vector(summary[right]), strict=True
                        )
                    ],
                ]
            )
        effects[before + "→" + after] = dict(
            n=len(pairs),
            mean=[mean(v) for v in zip(*(p[2] for p in pairs))],
            pairs=pairs,
        )
    write(D / "effects.json", effects)
    table(
        "逐因素平均计数差，匹配其余配置",
        header,
        [[k, *v["mean"]] for k, v in effects.items()],
    )
    items = []
    for k, ts in read(D / "latency.json").items():
        for v in ts:
            for w in ("1", "2", "4", "8"):
                r = v[w]
                items.append(
                    [
                        k,
                        v["rep"] + 1,
                        w,
                        r["n"],
                        v["first"],
                        *r["ms"],
                        r["qps"],
                        r["correct"],
                        r["drift"],
                        r["failed"],
                        r["calls_wrong"],
                    ]
                )
    table(
        "热时延与吞吐，首题为同遍共用，时间单位毫秒",
        "模型 遍 宽 n 首题 P50 P95 P99 请求每秒 整题正确 动作差 未对齐 调用异常",
        items,
    )
    (ROOT / "reports/r102-tables.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
