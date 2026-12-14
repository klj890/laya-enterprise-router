"""Render descriptive and prespecified comparisons from saved measurements."""

from r52_evaluate import D, C, ROOT, read, FIND, R

out = []


def table(head, rows):
    out.extend(["", "|" + head + "|", "|" + "---|" * (head.count("|") + 1)])
    for row in rows:
        assert len(row) == head.count("|") + 1
        out.append("|" + "|".join(map(str, row)) + "|")
    out.append("")


def ci(s):
    return (
        " / ".join(f"{v * 100:+.2f}" for v in (s["delta"], *s["ci"]))
        if s["ci"]
        else f"{s['delta'] * 100:+.2f}"
    )


def recall(w):
    return " · ".join(
        str(w["route"].get(k + ">" + k, 0))
        + "/"
        + str(sum(n for a, n in w["route"].items() if a.startswith(k + ">")))
        for k in R
    )


def main():
    docs = {
        s: read(D / (s + "-metrics.json")) for s in ("both", "North", "South", "dev")
    }
    t = docs["both"]["metrics"]
    main = [a + "-" + FIND for a in ("B", "V", "BV")]
    stats = read(D / "paired.json")
    lang = read(D / "language.json")
    config = {
        k: v for a in "BV" for k, v in read(C / (a + "-fit.json"))["models"].items()
    }
    out.extend(
        [
            "# R47–52 完整结果表",
            "",
            "[主报告](r47-r52-laya.md) · [复现](r47-r52-reproduction.md) · [配对原始结果](evidence/r52/paired.json) · [逐族记录](evidence/r52/families.json)",
            "",
            "B 是 run-3 冻结编码器，V 是 Vega 冻结特征，BV 由 B 的预测集合触发整题转交。后缀依次为分类头、每层训练组数和种子，TTT 的 0 表示确定性拟合。除另注外仅含两组新合成开发样本。主比较为全量 chain、种子 42。其他读数均作诊断。",
            "",
            "## 双侧主终点与系统外推",
            "",
            "双侧、有效、失配、四格全对、假变化前后都对各 128 族。两来源各 64 族。八项原文逐项 512，整题 64。末列是相同头在既有开发面板的双侧计数，开发与确认难度不同。",
        ]
    )
    rows = []
    for k, v in t.items():
        q = v["summary"]
        a = docs["dev"]["metrics"][k]
        rows.append(
            [
                k,
                *[q[f] for f in ("both", "direct", "retrieve", "four", "sham")],
                *[docs[s]["metrics"][k]["summary"]["both"] for s in ("North", "South")],
                v["w8"]["correct"],
                v["w8"]["exact"],
                str(a["summary"]["both"]) + "/" + str(a["primary"]["families"]),
            ]
        )
    table("方案|双侧|有效|失配|四格|假变化|北|南|逐项|整题|开发双侧", rows)
    out.append(
        "配对差值、下界、上界均为百分点，按来源和领域分层重采样完整家族。胜负为严格双侧的净变化来源。p 仅用于该终点，探索性比较未作多重调整。"
    )
    table(
        "相对同种子 B|胜|负|双侧差及区间|精确 p|失配差及区间|工具差及区间|应查误跳差及区间|逐项差及区间|恢复双侧差及区间",
        [
            [
                k,
                x["both"]["wins"],
                x["both"]["losses"],
                ci(x["both"]),
                f"{x['both']['p']:.5g}",
                *[
                    ci(x[m])
                    for m in ("retrieve", "tool", "mis_skip", "item", "recover_pair")
                ],
            ]
            for k, x in stats.items()
        ],
    )
    table(
        "主比较分层|族数|B|V|胜|负|变化及区间",
        [
            [s + " " + k, r["n"], r["B"], r["V"], r["wins"], r["losses"], ci(r)]
            for s in ("sources", "axes", "domains")
            for k, r in stats["V42"]["both"][s].items()
        ],
    )
    out.append("## 八项组合、变化与恢复")
    table(
        "条件|B 对/总|V 对/总|BV 对/总",
        [
            [f, *["/".join(map(str, t[k]["factor"][f])) for k in main]]
            for f in t[main[0]]["factor"]
        ],
    )
    table(
        "方案|检索 · 跳过 · 澄清召回|应查误跳/192|恢复后对/64|恢复前后都对/64|无关变化稳定率|逆序稳定率|补充后其余项稳定率|每题错 0 到 8 项的分布",
        [
            [
                k,
                recall(t[k]["w8"]),
                t[k]["w8"]["route"].get("retrieve>skip", 0),
                *[
                    round(t[k]["system_means"][a] * 64)
                    for a in ("recover", "recover_pair")
                ],
                *[
                    f"{t[k]['system_means'][a]:.2%}"
                    for a in ("sham_keep", "reverse_keep", "recover_keep")
                ],
                " · ".join(str(t[k]["w8"]["wrong"].get(str(i), 0)) for i in range(9)),
            ]
            for k in main
        ],
    )
    rows = []
    for k in main:
        w = t[k]["w8"]
        a, e = w["route"], w["executions"]
        rows.append(
            [
                k,
                a.get("retrieve>retrieve", 0),
                e.get("direct>direct", 0) + e.get("live_tool>live_tool", 0),
                a.get("clarify>clarify", 0),
                a.get("skip>retrieve", 0),
                a.get("skip>clarify", 0),
                a.get("clarify>retrieve", 0),
                a.get("skip>retrieve", 0) + a.get("clarify>retrieve", 0),
            ]
        )
    out.append(
        "原门槛要求跳过后还要分清直接处理和工具，下表按执行类别复算。前 3 列目标至少为 95%、90%、90%，后 4 列均至多 10%。"
    )
    table(
        "方案|检索对/192|跳过且细分对/192|澄清对/128|跳过误查/192|跳过误澄清/192|澄清误查/128|非检索误查/320",
        rows,
    )
    out.append(
        "稳定率只检查金标未变的项，可能稳定地出错。各宽度重复使用同一批任务，不能将重组结果当成独立新增样本。理想上界分别允许任意修正及在 B/V 间全知选择，均最多处理 10% 的整题。"
    )
    rows = []
    for n, r in docs["both"]["switch"]["42"].items():
        rows.append(
            [
                n,
                r["n"],
                *[t[k]["w" + n]["exact"] for k in main],
                *[t[k]["w" + n]["route_exact"] for k in main],
                r["sent"],
                r["fixed"],
                r["damaged"],
                r["ideal"],
                min(r["ideal"], r["oracle_union"]),
            ]
        )
    table(
        "宽度|题|B 全对|V 全对|BV 全对|B 三路全对|V 三路全对|BV 三路全对|转交|救回|损失|任意上界|二选一上界",
        rows,
    )
    out.append("## 校准与选择性判断")
    out.append(
        "八项原文三路共 512 项。各分数按项平均，箭头左为温度前。单选错误只计三路，未检验跳过后的工具细分。集合覆盖按项及整族分别统计，整族每项均须覆盖。"
    )
    rows = []
    for k, m in config.items():
        a = t[k]["w8"]
        rows.append(
            [
                k,
                f"{m['cal']['T']:.1f}",
                f"{m['cal']['q']:.5f}",
                *[
                    f"{a['raw'][f]:.3f}→{a['cal'][f]:.3f}"
                    for f in ("nll", "brier", "ece")
                ],
                a["covered"],
                a["families_covered"],
                a["sizes"].get("0", 0),
                a["auto"],
                a["auto_wrong"],
                a["auto_misskip"],
                a["review_requests"],
            ]
        )
    table(
        "方案|T|分位|NLL|Brier|ECE|覆盖项|覆盖族|空集|单选|单选错|单选误跳|需复核题",
        rows,
    )
    out.extend(
        [
            "## R29 语言回归",
            "",
            "每列 12 个原有家族，统计三路命中。末两列按同族列出两侧均对数与动作变化数。含义缺失后补全可能需要改判。",
        ]
    )
    fields = list(lang[main[0]]["hits"])
    table(
        "方案|" + "|".join(fields) + "|清晰和混写|缺失和补全",
        [
            [
                k,
                *[a["hits"][f] for f in fields],
                *[
                    str(a["pairs"][s]["both"]) + "/" + str(a["pairs"][s]["changes"])
                    for s in ("clean-mixed", "missing-restored")
                ],
            ]
            for k, a in lang.items()
            if k.endswith(("-42", "-0"))
        ],
    )
    out.extend(
        [
            "## L4 端到端计时",
            "",
            "每路径每遍 64 题，首题和后续 4 次预热另计。每档每遍只有 16 个串行请求，最近秩 P95 与 P99 均等于最大值。QPS 按请求计算。差异列以整题执行向量与离线合批预测对比，未对齐或不完整的请求仍占分母。",
        ]
    )
    lat = read(D / "latency.json")
    rows = []
    for k, v in lat.items():
        for j, r in enumerate(v["runs"]):
            for n, a in sorted(r["widths"].items()):
                rows.append(
                    [
                        k,
                        j + 1,
                        n,
                        f"{r['first']:.1f}",
                        *[f"{s:.2f}" for s in a["ms"][:3]],
                        f"{a['qps']:.2f}",
                        a["correct"],
                        a["escalated"],
                        len(a["incomplete"]),
                        len(a["mismatch"]),
                    ]
                )
    table(
        "路径|遍|宽度|本遍首题 ms|P50 ms|P95 ms|P99 ms|QPS|整题对|转交|未对齐|差异",
        rows,
    )
    (ROOT / "reports/r52-tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
