"""Generate descriptive tables and keep the predefined comparison separate."""

from statistics import mean
from r113_data import ROOT, D, DOM, AUTH, read, TAGS
from r120_score import BASE, MAIN


def tables():
    a = read(D / "paired.json")
    scores = a["scores"]
    t = read(D / "latency.json")
    lines = [
        "# R122　开发比较明细",
        "",
        "R92 为冻结基线。预登记主候选为 event-direction-42。其余臂为描述性对照，不据此返选。材料、指代、有效性和单状态每项分母 144。主终点等权平均三组全对率。",
        "",
    ]

    def table(title, columns, rows):
        lines.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(columns) + "|",
                "|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|",
            ]
        )
        for row in rows:
            assert len(row) == len(columns)
            lines.append("|" + "|".join(map(str, row)) + "|")
        lines.append("")

    def pct(x):
        return f"{100 * x:.2f}"

    def vals(s):
        return [
            s["primary"] * 100,
            *[s["groups"][j] for j in ["material", "reference", "validity"]],
            s["n"] / 41.76,
            s["false_tool"],
            s["old"],
            s["eight"],
        ]

    cols = [
        "主终点 %",
        "材料",
        "指代",
        "有效性",
        "四类 %",
        "误工具 /3744",
        "旧 /720",
        "八项 /768",
    ]
    rows = []
    for mode in ["legacy", "tail", "event", "semantic"]:
        for obj in ["ce", "direction", "hard"]:
            key = mode + "-" + obj
            group = [vals(scores[key + "-" + str(i)]) for i in (42, 17, 73)]
            rows.append([key, *[f"{mean(a):.2f}" for a in zip(*group, strict=True)]])
    table("同一组合的三个种子均值", ["组合", *cols], rows)
    table(
        "全部单模型",
        ["模型", *cols, "八项整题 /96"],
        [
            [
                key,
                *[f"{x:.2f}" if isinstance(x, float) else x for x in vals(s)],
                s["whole"],
            ]
            for key, s in scores.items()
        ],
    )
    keys = [
        BASE,
        "legacy-direction-42",
        "tail-direction-42",
        MAIN,
        "semantic-direction-42",
    ]
    names = ["R92", "原特征", "末行", "事件", "分开编码"]
    table(
        "seed42 方向监督，逐状态正确",
        ["状态", *names],
        [[j, *[scores[k]["states"][j] for k in keys]] for j in TAGS],
    )
    table(
        "每组全部正确",
        ["组", *names],
        [[j, *[scores[k]["groups"][j] for k in keys]] for j in scores[BASE]["groups"]],
    )
    table(
        "输入碰撞，相反标签且原问题相同",
        ["对照", *names[1:]],
        [
            [j, *[len(v[j]) for v in read(D / "infer.json")["collisions"].values()]]
            for j in read(D / "infer.json")["collisions"]["legacy"]
        ],
    )
    table(
        "来源及领域，主终点和四类准确率 %",
        ["分组", "R92 主", "事件主", "R92 四类", "事件四类"],
        [
            [j, *[pct(scores[k][field][j][i]) for i in [0, 1] for k in [BASE, MAIN]]]
            for field, groups in [("by_author", AUTH), ("by_domain", DOM)]
            for j in groups
        ],
    )
    lines.extend(
        [
            "支持行以原文给出该对象字段为准，可被后续更新推翻。没有匹配材料标 0。事件行只标所问规则或指代相关的最后一条变动，0 表示无关或不存在。无目标时命中 0 也计入该项。目标来源行只在五个明确指代状态考查，要求仅含选中对象。",
            "",
        ]
    )
    table(
        "事件表示的读取诊断，每状态 144",
        [
            "状态",
            "应有依据",
            "支持行命中",
            "事件行命中",
            "目标来源命中/适用",
            "两行全对",
            "且动作正确",
        ],
        [
            [
                j,
                v["present"],
                v["support"],
                v["event"],
                str(v["target"]) + "/" + str(v["target_n"]) if v["target_n"] else "—",
                v["both"],
                v["both_action"],
            ]
            for j, v in a["trace"].items()
        ],
    )
    table(
        "事后对象替换，similar 表示最长共有连续子串至少三字",
        [
            "模型",
            "状态",
            "分层",
            "族数",
            "改前正确",
            "改后正确",
            "双对",
            "动作不变",
            "选中事件行号相同¹",
        ],
        [
            [k, j, g, *v.values()]
            for k, sets in read(D / "target.json")["metrics"].items()
            for j, sub in sets.items()
            for g, v in sub.items()
        ],
    )
    lines.extend(
        ["¹ 行号是同一事件提取器的诊断值，R92 自身未调用该提取器。分层只作描述。", ""]
    )
    table(
        "加载、首次请求、热单题波动和内存",
        [
            "方案",
            "载入 s",
            "首次 ms",
            "三轮 p95 ms",
            "末次采样分配最大 MiB",
            "驱动最大 MiB",
            "累计进程峰值 MiB",
            "串行不一致",
        ],
        [
            [
                k,
                f"{v['load']:.3f}",
                f"{v['first']:.2f}",
                " / ".join(f"{j:.2f}" for j in v["1"]["rep95"]),
                *[round(v[j] / 2**20, 1) for j in ("allocated", "driver", "rss")],
                len(v["changed"]),
            ]
            for k, v in t.items()
        ],
    )
    for n in ["1", "2", "4", "8"]:
        table(
            n + " 项，每次请求一次编码调用，各阶段均值与总分位均为 ms",
            [
                "方案",
                "请求",
                "输入文本数",
                "实际 token",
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
                        f"{x:.2f}"
                        for x in [
                            *[
                                v[n][j]
                                for j in (
                                    "texts",
                                    "tokens",
                                    "plan",
                                    "encode",
                                    "readout",
                                )
                            ],
                            *v[n]["ms"],
                            v[n]["rps"],
                        ]
                    ],
                ]
                for k, v in t.items()
            ],
        )
    return "\n".join(lines)


if __name__ == "__main__":
    (ROOT / "reports/r122-tables.md").write_text(tables())
