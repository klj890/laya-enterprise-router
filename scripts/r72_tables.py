"""All arms and descriptive factorial contrasts from fixed evidence."""

from itertools import product
import numpy as np
from r64_panel import D, ROOT, OLD, NEW, read, write


def main():
    scores = read(D / "summary.json")
    pairs = read(D / "paired.json")
    lines = [
        "# R63–72　模型、反例与计时明细",
        "",
        "[研究报告](r63-r72-assertion.md) · [复现](r63-r72-reproduction.md) · [配对原始数据](evidence/r72/paired.json)",
        "",
        "## 全量模型",
        "",
        "old 为 R62 原 QL+。one、two、empty、filter 只换旧头的可见材料。raw、null、rich、new 是新训练臂，依次为旧特征、带空段的旧特征、新增信号但不剔除片段、新增信号并允许空段。训练名从左至右为特征类型、DMN 开关、排列编号、每层组数、种子。主候选 new-111-0-8-42。",
        "",
        "四状态全对每列 96 族，来源分列各 48。有效、仅提及、错条件、旧值每列 96。误跳每列 288，越低越好。旧八项逐项 768、整题 96、应查误跳 288、工具 96。",
    ]

    def table(head, rows):
        lines.extend(["", "|" + head + "|", "|" + "---|" * (head.count("|") + 1)])
        for r in rows:
            assert len(r) == head.count("|") + 1
            lines.append("|" + "|".join(map(str, r)) + "|")
        lines.append("")

    rows = []
    for k, x in sorted(scores.items()):
        a = x["fresh"]
        b = x["regression"]
        rows.append(
            [
                k,
                a["q_plain"],
                a["sources"]["Ink"]["q_plain"],
                a["sources"]["Orbit"]["q_plain"],
                *[
                    a[j]
                    for j in (
                        "valid",
                        "mention",
                        "wrong",
                        "expired",
                        "q_plain_skip",
                        "q_echo_skip",
                        "paraphrase_plain",
                    )
                ],
                b["buckets"]["8"][2],
                b["exact"],
                round(b["misskip"] * 3),
                b["tool"],
            ]
        )
    table(
        "模型|全对|Ink|Orbit|有效|仅提及|错条件|旧值|误跳|近词误跳|改写全对|旧逐项|旧整题|旧误跳|旧工具",
        rows,
    )
    lines.extend(
        [
            "## 配对差异",
            "",
            "与相同种子 old 比较，百分点按差值 / 下界 / 上界列出。仅主候选的原问无索引四状态全对为主检验。",
        ]
    )

    def ci(v):
        return " / ".join(f"{a * 100:+.2f}" for a in (v["delta"], *v["ci"]))

    table(
        "模型|胜|负|p|四状态|有效|错条件|过期|应查误跳|近词四状态|旧工具",
        [
            [
                k,
                x["fresh_q_plain"]["won"],
                x["fresh_q_plain"]["lost"],
                f"{x['fresh_q_plain']['p']:.5g}",
                *[
                    ci(x[z])
                    for z in (
                        "fresh_q_plain",
                        "fresh_valid",
                        "fresh_wrong",
                        "fresh_expired",
                        "fresh_misskip",
                        "fresh_q_echo",
                        "regression_tool",
                    )
                ],
            ]
            for k, x in pairs.items()
        ],
    )
    lines.extend(
        [
            "## 训练三因素与规模",
            "",
            "每格为计数均值。三个种子在同一面板重复，不能累加分母。最后三行将每个开关的开减关，对另外两个因素的四种组合和种子等权平均。",
        ]
    )

    def stats(k):
        a = scores[k]["fresh"]
        b = scores[k]["regression"]
        return [
            a["q_plain"],
            a["valid"],
            a["q_plain_skip"],
            a["q_echo_skip"],
            b["index_wrong"],
            b["buckets"]["8"][2],
            b["exact"],
        ]

    def avg(tag):
        return np.mean([stats(tag + str(seed)) for seed in (42, 17, 73)], 0)

    factors = {
        "".join(x): avg("new-" + "".join(x) + "-0-8-") for x in product("01", repeat=3)
    }
    main_effect = {
        k: np.mean([v for b, v in factors.items() if b[i] == "1"], 0)
        - np.mean([v for b, v in factors.items() if b[i] == "0"], 0)
        for i, k in enumerate(("D", "M", "N"))
    }
    h = "|全对/96|有效/96|误跳/288|近词误跳/288|旧索引误跳/96|旧逐项/768|旧整题/96"
    table(
        "DMN" + h,
        [[k, *[f"{n:.2f}" for n in v]] for k, v in {**factors, **main_effect}.items()],
    )
    scale = {
        f"{order}-{n}": avg(f"new-111-{order}-{n}-")
        for n in (2, 4, 8)
        for order in ((0, 6801, 6802) if n < 8 else (0,))
    }
    table("排列与规模" + h, [[k, *[f"{n:.2f}" for n in v]] for k, v in scale.items()])
    write(
        D / "factors.json",
        {k: v.tolist() for k, v in {**factors, **main_effect, **scale}.items()},
    )
    lines.extend(
        [
            "## 同义、干扰、互补和撤销",
            "",
            "每列分母 96。互补严格要求两种顺序都直接处理、两种单独给段都检索。撤销严格要求原文和撤销提示前置后置均正确。",
        ]
    )
    keys = [
        OLD,
        "one-42",
        "two-42",
        "filter-42",
        "empty-42",
        "raw-111-0-8-42",
        "null-111-0-8-42",
        "rich-111-0-8-42",
        NEW,
        "new-111-0-8-17",
        "new-111-0-8-73",
    ]
    table(
        "模型|原问|普通|近词|改写|改写普通|改写近词|原问和改写均全对|互补|倒序|仅左|仅右|互补严格|撤销前置|撤销后置|撤销严格",
        [
            [
                k,
                *[
                    scores[k]["fresh"][j]
                    for j in (
                        "q_plain",
                        "q_neutral",
                        "q_echo",
                        "paraphrase_plain",
                        "paraphrase_neutral",
                        "paraphrase_echo",
                        "both_forms",
                        "both",
                        "reversed",
                        "left",
                        "right",
                        "two_sided",
                        "before",
                        "after",
                        "revoke_pair",
                    )
                ],
            ]
            for k in keys
        ],
    )
    lines.extend(
        [
            "## 旧语言与恢复回归",
            "",
            "前九列各 12 族。指代补全前后、删证据前后和近词索引双侧均按旧面板 96 族。",
        ]
    )
    langs = list(scores[OLD]["fresh"]["lang"])
    table(
        "模型|" + "|".join(langs) + "|恢复双侧|删证据双侧|索引双侧|索引误跳",
        [
            [
                k,
                *scores[k]["fresh"]["lang"].values(),
                *[
                    scores[k]["regression"][j]
                    for j in ("recovery", "delete_pair", "index_pair", "index_wrong")
                ],
            ]
            for k in keys
        ],
    )
    lines.extend(
        [
            "## 事后时间信号消融",
            "",
            "每格为原始→关闭。新题错工具和错直接分母均为 288。有效、四状态全对、旧工具和旧整题分母均为 96，旧逐项为 768。",
        ]
    )
    table(
        "模型|错工具|错直接|有效|四状态|旧工具|旧逐项|旧整题",
        [
            [
                k,
                *[
                    str(x["original"][v]) + "→" + str(x["off"][v])
                    for v in x["original"]
                ],
            ]
            for k, x in read(D / "cue.json")["results"].items()
            if "off" in x
        ],
    )
    lines.extend(
        [
            "## 端到端实测",
            "",
            "首项每路径每遍单独统计，另有 4 次预热。热样本每遍单项 96，其余各 16。分位单位毫秒。",
        ]
    )
    table(
        "路径|遍|宽度|首题|热 P50|P95|P99|请求/秒|整题对|未对齐|动作变化|额外调用",
        [
            [
                k,
                i + 1,
                w,
                f"{v['first']:.2f}",
                *[f"{a:.2f}" for a in t["ms"]],
                f"{t['qps']:.2f}",
                t["correct"],
                t["failed"],
                len(t["drift"]),
                t["extra"],
            ]
            for k, tr in read(D / "latency.json").items()
            for i, v in enumerate(tr)
            for w, t in sorted(v["widths"].items())
        ],
    )
    (ROOT / "reports/r72-tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
