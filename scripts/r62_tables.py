"""Regenerate compact Markdown tables, no training."""

from r54_panel import D, ROOT, read
from r61_analysis import PRIMARY, BASE


def main():
    m = read(D / "metrics.json")
    d = read(D / "diagnostics.json")
    t = read(D / "latency.json")
    pairs = read(D / "pairs.json")
    out = [
        "# R53–62 统计附表",
        "",
        "[报告](r53-r62-evidence.md) · [预登记](../docs/plans/r53-r62-evidence.md) · [原始计数](evidence/r62/metrics.json) · [分层区间](evidence/r62/pairs.json)",
        "",
        "## 模型、读出与样本量",
        "",
        "均为执行动作。主双侧是完整八项中有效证据直接处理，删去它后检索。规则双侧是同值四格指定行在匹配和失配时都正确。两者任务和分母不同。来源各 48 个系统族和 32 个四格族。后缀依次标拟合组数（每层 2、4、8）和种子。J/X 是联合/三视图，lin 是线性，pca 是白化后线性，ttt 是原生 TTT。Q 仅问题，L 仅文本信号，QL 结合两者，plus 加入训练对照。B 为完整历史，pick 为字符选段，oracle 为作者分配段，none 为无历史。",
    ]

    def table(head, rows):
        out.extend(["", "|" + head + "|", "|" + "---|" * (head.count("|") + 1)])
        for row in rows:
            assert len(row) == head.count("|") + 1
            out.append("|" + "|".join(map(str, row)) + "|")
        out.append("")

    table(
        "模型|主双侧/96|海/48|山/48|有/96|删/96|规则双侧/64|匹配/64|失配/64|四格/64|八项逐项/768|整题/96|应查误跳/288|开发逐项/512",
        [
            [
                k,
                r["primary"],
                *r["primary_sources"].values(),
                *[
                    r[f]
                    for f in ("valid", "delete", "both", "match", "mismatch", "four")
                ],
                r["w"]["8"]["items"],
                r["w"]["8"]["exact"],
                round(r["mis_skip"] * 3),
                d["dev"][k]["w"]["8"]["items"] if k in d["dev"] else "—",
            ]
            for k, r in m.items()
        ],
    )
    out.append("## 相对同种子 B 的配对变化")
    out.append(
        "差值 / 下界 / 上界以百分点表示。胜负和精确 p 为主双侧计数，预登记检验只涉及 plus-8-42，其他仅描述。"
    )

    def ci(a):
        return " / ".join(f"{v * 100:+.2f}" for v in [a["delta"], *a["ci"]])

    table(
        "模型|胜|负|主双侧|p|规则失配|八项失配|工具|应查误跳|整题",
        [
            [
                k,
                x["primary"]["wins"],
                x["primary"]["losses"],
                ci(x["primary"]),
                f"{x['primary']['p']:.5g}",
                *[
                    ci(x[z])
                    for z in ("mismatch", "invalid", "tool", "mis_skip", "exact")
                ],
            ]
            for k, x in pairs.items()
        ],
    )
    keys = [
        BASE,
        "pick-42",
        "oracle-42",
        "none-42",
        "Q-8-42",
        "L-8-42",
        "QL-8-42",
        PRIMARY,
        "J-ttt",
        "X-ttt",
    ]
    out.extend(
        [
            "## 同题干预与规则切片",
            "",
            "前九列每列 96 族。仅段与位置变体应该直接处理，删段和等长替换应检索，近词和普通索引仍应直接处理。后四列为不同轴的规则双侧，每列 16 族。",
        ]
    )
    table(
        "模型|全段|仅段|首|中|末|删除|替换|近词|普通|对象|字段|范围|时间",
        [
            [
                k,
                *[
                    m[k][s]
                    for s in (
                        "valid",
                        "alone",
                        "front",
                        "middle",
                        "end",
                        "delete",
                        "replace",
                        "near",
                        "neutral",
                    )
                ],
                *[m[k]["axes"][s] for s in ("object", "field", "scope", "time")],
            ]
            for k in keys
        ],
    )
    out.append("## 拆分后执行及补全")
    table(
        "模型|澄清/192|缺值/96|失配/192|已有值/96|工具/96|转换/96|补全/96|前后均对/96|假变化稳定率|逆序稳定率|1/2/4/8 项全对数",
        [
            [
                k,
                *[
                    m[k]["factor"][s][0]
                    for s in (
                        "ambiguous",
                        "missing",
                        "invalid",
                        "valid",
                        "tool",
                        "transform",
                    )
                ],
                m[k]["recovered"],
                m[k]["recovered_pair"],
                *[f"{m[k][s] / 96:.2%}" for s in ("sham", "reverse")],
                " / ".join(str(m[k]["w"][s]["exact"]) for s in ("1", "2", "4", "8")),
            ]
            for k in keys
        ],
    )
    out.append(
        "各宽度分母依次 768、384、192、96。相同问题重新组合，不能累加为独立证据。稳定可能包括一直判错。"
    )
    out.extend(
        [
            "## 旧语言与压力面板",
            "",
            "语言各列 12 族，按外层三路判断。压力各类 8 题，表格为子项对数/整题对数，沿用旧标注。",
        ]
    )
    fields = list(d["lang"][BASE])
    stress = list(d["stress"][BASE])
    table(
        "模型|" + "|".join(fields + stress),
        [
            [
                k,
                *d["lang"][k].values(),
                *[
                    str(d["stress"][k][s]["items"])
                    + "/"
                    + str(d["stress"][k][s]["exact"])
                    for s in stress
                ],
            ]
            for k in keys
            if k in d["lang"]
        ],
    )
    out.extend(
        [
            "## 实际端到端计时",
            "",
            "本机同进程串行，每格 16 个热请求，P95 和 P99 均为最大值。首题每遍每路径一次。未对齐和变化按整题执行向量核对，未对齐按错误计。",
        ]
    )
    table(
        "路径|遍|任务数|本遍首题 ms|P50 ms|P95 ms|P99 ms|请求/秒|整题对|没对齐|离线差异",
        [
            [
                k,
                i + 1,
                n,
                f"{v['first']:.2f}",
                *[f"{a:.2f}" for a in x["quantiles"]],
                f"{x['qps']:.2f}",
                x["exact"],
                x["unaligned"],
                len(x["drift"]),
            ]
            for k, reps in t.items()
            for i, v in enumerate(reps)
            for n, x in sorted(v["widths"].items())
        ],
    )
    out.extend(
        [
            "## 事后负对照",
            "",
            "每格三项依次为有证据直接处理数、无证据误跳数、同题两侧都对数。分母各 96，误跳越低越好。近词索引和普通索引等字符长，都写明不含条款。",
        ]
    )
    table(
        "模型|无索引|普通索引|近词索引",
        [
            [
                k,
                *[
                    " / ".join(str(z[a][v]) for v in ("direct", "wrong_skip", "both"))
                    for a in ("original", "_neutral", "_near")
                ],
            ]
            for k, z in read(D / "index.json")["heads"].items()
        ],
    )
    (ROOT / "reports/r62-tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
