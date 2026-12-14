"""Render tables from the sealed comparisons."""

from r103_unified import D, ARMS, HEADS, ORDER, read, ROOT
from statistics import median


def pct(v):
    return f"{100 * v:.2f}"


def make():
    a = read(D / "paired.json")
    s = a["results"]
    t = read(D / "latency.json")
    h = read(D / "history.json")["result"]
    r = read(D / "replay.json")["arms"]
    lines = [
        "# R112 八版本统一开发比较",
        "",
        "E3 指本地配方复现，mix 为 V3 混合读出。policy 是 run-3 禁止自动跳过后的离线动作。其余均为原始判断。R、S、C 依次为检索、跳过和澄清，D、T 分别为直接答和实时工具。百分数均以 % 为单位。",
        "",
    ]

    def table(title, headers, rows):
        lines.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(headers) + "|",
                "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
            ]
        )
        for row in rows:
            assert len(row) == len(headers)
            lines.append("|" + "|".join(map(str, row)) + "|")
        lines.append("")

    def ci(v):
        return " 到 ".join(map(pct, v))

    table(
        "主集与敏感性",
        [
            "版本",
            "宏召回",
            "95% 区间",
            "正确 /720",
            "准确率",
            "R /336",
            "S /240",
            "C /144",
            "R 误跳",
            "去边界宏召回",
            "压力 /384",
        ],
        [
            [
                k,
                pct(v["ba"]),
                ci(v["ci"]) if "ci" in v else "—",
                v["micro"],
                pct(v["micro"] / 720),
                *[v["cm"][i][i] for i in range(3)],
                v["cm"][0][1],
                pct(v["sensitivity"]),
                v["stress"],
            ]
            for k, v in s.items()
        ],
    )
    lines.append(
        f"去边界分析保留 {48 - len(a['excluded'])} 族。压力准确计数只含额外八项。下列四类指标只统计原生区分 D/T 的头。"
    )
    table(
        "四种执行动作",
        [
            "版本",
            "正确 /720",
            "R /336",
            "D /144",
            "T /96",
            "C /144",
            "D 误调 T",
            "T 被判 D",
            "动态双对 /48",
            "材料四态 /48",
        ],
        [
            [
                k,
                s[k]["four"],
                *[s[k]["cm4"][i][i] for i in range(4)],
                s[k]["cm4"][1][2],
                s[k]["cm4"][2][1],
                s[k]["four_pairs"]["live"],
                s[k]["four_pairs"]["material"],
            ]
            for k in HEADS
        ],
    )
    table(
        "每组全部答对的家族数，分母 48",
        ["配对或组合", *s],
        [[key, *[v["pairs"][key] for v in s.values()]] for key in s[ARMS[0]]["pairs"]],
    )
    lines.extend(
        [
            "material 为有效、提及、错对象、过期。referent 为空、唯一、并列、选定。rule 与 live 各比较无材料和有效材料。mixed 为混写无材料和有材料。clean_noise 要求原句与混写两组都正确。withdraw 为有效、撤销、恢复。selection 为选定、收回、重选。irrelevant 为有效、无关撤销、引用。order 为有效与异对象材料前后互换。joint 要求 rule、live、撤销、恢复、双对象和 selection 同时正确。",
            "",
        ]
    )
    table(
        "逐状态三路正确，分母 48",
        ["状态", *s],
        [[j, *[v["states"][j] for v in s.values()]] for j in ORDER],
    )
    for sub, title in [
        ("by_author", "来源"),
        ("by_domain", "领域"),
        ("leave_out", "删除该领域后"),
    ]:
        table(
            title + "的宏召回",
            ["分组", *ARMS],
            [[j, *[pct(s[k][sub][j]) for k in ARMS]] for j in s[ARMS[0]][sub]],
        )
    table(
        "问句长度，按字符计",
        ["版本", "≤15", "16–25", "≥26"],
        [[k, *["/".join(map(str, v)) for v in s[k]["length"].values()]] for k in ARMS],
    )
    table(
        "相反标签却有完全相同的输入，分母 48",
        ["配对", *HEADS],
        [
            [j, *[len(r[k]["collisions"][j]) for k in HEADS]]
            for j in r["R62"]["collisions"]
        ],
    )
    table(
        "历史属性探针，二元任务单独给定",
        [
            "任务-末行-差分",
            "训练 /96",
            "口语 /48",
            "新题碰撞 /48",
            "新题双对 /48",
            "全状态 /48",
            "各状态正确",
        ],
        [
            [
                k,
                v["train"]["both"],
                v["old_wording_holdout"]["both"],
                v["collision"],
                v["both"],
                v["all"],
                " / ".join(map(str, v["states"].values())),
            ]
            for k, v in h.items()
        ],
    )
    lines.extend(
        [
            "撤销按有效、撤销、恢复、无关、引用、错项在前、错项在后排列。选择按未选、选定、收回、重选排列。",
            "",
        ]
    )
    table(
        "家族配对，前者减后者，差为百分点",
        ["版本", "差", "95% 区间", "胜/负", "原始 p", "Holm p", "5 点规划族数"],
        [
            [
                k,
                pct(v["delta"]),
                ci(v["ci"]),
                f"{v['win']}/{v['loss']}",
                f"{v['p']:.5f}",
                f"{v['holm']:.5f}",
                v["n5"],
            ]
            for k, v in a["pairs"].items()
        ],
    )
    table(
        "载入与量测，三次中位",
        [
            "版本",
            "加载秒",
            "首次 ms",
            "单题规划 ms",
            "单题读出 ms",
            "三轮单题 p95 ms",
            "单题复算差异 /288",
        ],
        [
            [
                k,
                f"{median(v['load_s']):.3f}",
                f"{median(v['first_ms']):.2f}",
                f"{v['1']['plan']:.3f}",
                f"{v['1']['cpu']:.3f}",
                " / ".join(f"{a:.2f}" for a in v["1"]["rep95"]),
                len(v["serial_changes"]),
            ]
            for k, v in t.items()
        ],
    )
    for n in ("1", "2", "4", "8"):
        table(
            n + " 项热请求，毫秒",
            ["版本", "请求数", "p50", "p95", "p99", "请求/秒"],
            [
                [k, v[n]["n"], *[f"{a:.2f}" for a in v[n]["ms"]], f"{v[n]['rps']:.2f}"]
                for k, v in t.items()
            ],
        )
    lines.extend(
        [
            "首调用为同一进程内每次重新加载权重后独立计时，可能复用系统缓存。热请求复用相同题目三轮，单题 96 条，多项每档 16 条。p99 是样本分位，不代表服务承诺。",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    (ROOT / "reports/r112-tables.md").write_text(make())
