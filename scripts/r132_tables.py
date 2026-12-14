"""Produce tables from immutable evaluation outputs."""

from statistics import mean
from r123_panel import ROOT, D, BASE, MAIN, TAGS, GROUPS, read, SEEDS


def make():
    a = read(D / "paired.json")
    s = a["scores"]
    keys = ["R92", BASE, MAIN, "joint-ce-42"]
    text = [
        "# R132 全部开发结果",
        "",
        "R122 为 event-direction-42。主候选为 joint-pair-42。每族 32 个判断。主指标是撤销和恢复两种对象替换双对率的平均，按百分数表示。每组 216 族。",
        "",
    ]

    def table(title, cols, rows):
        text.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(cols) + "|",
                "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|",
            ]
        )
        for row in rows:
            assert len(row) == len(cols)
            text.append("|" + "|".join(map(str, row)) + "|")
        text.append("")

    def pct(v):
        return f"{v * 100:.2f}"

    table(
        "20 臂，主面板和旧能力",
        [
            "模型",
            "主 %",
            "四类 %",
            "撤销",
            "恢复",
            "异字段",
            "恢复字段",
            "误工具 /6480",
            "旧 /4176",
            "旧 /720",
            "原替换撤销 /144",
            "原替换恢复 /144",
        ],
        [
            [
                k,
                pct(v["main"]),
                pct(v["hit"] / 6912),
                *[
                    v["groups"][i]
                    for i in ["withdraw", "restore", "field", "recover_field"]
                ],
                v["tool"],
                v["r122"],
                v["r112"],
                *v["natural"],
            ]
            for k, v in s.items()
        ],
    )
    table(
        "八任务与敏感性",
        [
            "模型",
            "新逐项 /1728",
            "新整题 /216",
            "旧逐项 /768",
            "旧整题 /96",
            "交叉措辞主 %",
            "去边界主 %",
        ],
        [
            [k, *v["multi"], *v["old8"], pct(v["cross"]), pct(v["omitted"])]
            for k, v in s.items()
        ],
    )
    averages = []
    for m in ("full", "split", "joint"):
        for j in ("ce", "pair"):
            vs = [s[f"{m}-{j}-{i}"] for i in SEEDS]
            averages.append(
                [
                    m + "-" + j,
                    *[
                        f"{mean(x):.2f}"
                        for x in zip(
                            *[
                                [
                                    v["main"] * 100,
                                    v["hit"] / 69.12,
                                    v["multi"][1],
                                    v["old8"][0],
                                ]
                                for v in vs
                            ],
                            strict=True,
                        )
                    ],
                ]
            )
    table(
        "每组合三个种子算术平均",
        ["组合", "主 %", "四类 %", "新八项整题 /216", "旧八项逐项 /768"],
        averages,
    )
    for name, labels in [("groups", GROUPS), ("state", TAGS)]:
        table(
            "组合全对" if name == "groups" else "逐状态正确",
            ["项目", *keys],
            [[j, *[s[k][name][j] for k in keys]] for j in labels],
        )
    for j in ["author", "domain", "similarity"]:
        table(
            j + " 分层主指标 %",
            ["分层", "族数", *keys],
            [
                [
                    v,
                    s[BASE]["strata"][j][v][0],
                    *[pct(s[k]["strata"][j][v][1]) for k in keys],
                ]
                for v in s[BASE]["strata"][j]
            ],
        )
    table(
        "只作诊断的槽位干预",
        ["提供专名或字段", "主 %", "撤销", "恢复", "字段撤销", "字段恢复"],
        [[j, pct(v["main"]), *v["groups"].values()] for j, v in a["oracle"].items()],
    )
    table(
        "事后措辞变化，主指标 %",
        ["方法", *keys[1:]],
        [
            [j, *[pct(v[k][j]["main"]) for k in keys[1:]]]
            for v in [read(D / "sensitivity.json")["results"]]
            for j in v[BASE]
        ],
    )
    z = read(D / "source.json")["groups"]
    table(
        "去歧义与假设改标，按正确数",
        [
            "模型",
            "原 /6912",
            "删除整组 /6696",
            "改一项 /6912",
            "改同类 /6912",
            "有库 /216",
            "私有 /216",
            "已给 /216",
            "有库与私有双对 /216",
        ],
        [
            [
                k,
                z[k]["original"],
                z[k]["drop"],
                z[k]["first_retrieve"],
                z[k]["all_retrieve"],
                *z[k]["correct"],
                z[k]["both"],
            ]
            for k in keys
        ],
    )
    table(
        "旧 R122 原句与派生状态，正确数 /144",
        ["状态", *keys[1:]],
        [
            [j, *[v[k]["old_states"][j] for k in keys[1:]]]
            for v in [read(D / "replay.json")["summaries"]]
            for j in v[BASE]["old_states"]
        ],
    )
    t = read(D / "latency.json")
    table(
        "重载与热运行，MPS 与进程内存 MiB",
        [
            "模型",
            "载入 s",
            "首调 ms",
            "单题三轮 p95 ms",
            "MPS 已分配",
            "驱动",
            "进程累计峰值",
            "串批差异",
        ],
        [
            [
                k,
                f"{v['load']:.3f}",
                f"{v['first']:.2f}",
                " / ".join(f"{u:.2f}" for u in v["single1"]["rep95"]),
                *[round(v[j], 1) for j in ("allocated", "driver", "peak_rss_process")],
                len(v["changes"]),
            ]
            for k, v in t.items()
        ],
    )
    for n in ("single1", "new8", "old2", "old4", "old8"):
        table(
            n + " 热请求，阶段均值和总延迟分位的单位为 ms",
            [
                "模型",
                "次数",
                "token",
                "编码调用",
                "规划",
                "编码",
                "读出",
                "p50",
                "p95",
                "p99",
                "请求/秒",
            ],
            [
                [
                    k,
                    v[n]["n"],
                    *[
                        f"{u:.2f}"
                        for u in [
                            *[
                                v[n][j]
                                for j in ["tokens", "calls", "plan", "encode", "cpu"]
                            ],
                            *v[n]["ms"],
                            v[n]["rps"],
                        ]
                    ],
                ]
                for k, v in t.items()
            ],
        )
    return "\n".join(text)


if __name__ == "__main__":
    (ROOT / "reports/r132-tables.md").write_text(make())
