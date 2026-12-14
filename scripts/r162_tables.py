"""Render the locked development comparisons."""

from r153_inputs import D, MAIN, BASE, PANELS, AUTH, DOM, TYPES, read


def render():
    res = read(D / "metrics.json")
    arms = res["arms"]
    fit = read(D / "fit.json")
    out = [
        "# R162 单次决策结果全表",
        "",
        "所有输入为合成开发数据。zero 为不加偏置。最低误查数和最高命中数按统一平移检索分数计算，分别要求召回至少 95% 和误查率不超过 10%。policy 只有离线策略动作，省略排序。",
        "",
        "## 训练家族折外，单位 %",
        "",
        "|方案|偏置|V2 正确率|V3 正确率|最差来源缺口|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, d in fit["selected"].items():
        out.append(
            f"|{k}|{d['bias']:.2f}|{d['v2']['accuracy'] * 100:.2f}|{d['v3']['accuracy'] * 100:.2f}|{d['max_gap'] * 100:.2f}|"
        )
    for s, title in zip(
        ("new", "RS", *PANELS),
        (
            "新单句",
            "新配对，仅 R 和 S",
            "R152 单句",
            "R152 历史",
            "R142 单句",
            "R142 历史",
            "V2 验证",
            "R132",
            "R112",
        ),
        strict=True,
    ):
        a = arms[MAIN][s]
        out += [
            "",
            f"## {title}，应查 {a['positives']} 条，无需查 {a['negatives']} 条",
            "",
            "|方案|准确率 %|检索召回 %|误查 %|澄清召回 %|漏检|误查|最低误查|最高命中|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, record in arms.items():
            if s not in record:
                continue
            t = record[s]
            c = t["cm"]
            cells = "".join(
                "—|" if t[v] is None else f"{100 * t[v]:.2f}|"
                for v in ("accuracy", "recall", "fpr", "clarify")
            )
            bound = "—|—|" if k == "policy" else f"{t['min_fp']}|{t['max_tp']}|"
            out.append(f"|{k}|{cells}{sum(c[0][1:])}|{c[1][0] + c[2][0]}|{bound}")
    out += [
        "",
        "## 新题分层",
        "",
        "类型只含成对的 R 与 S 请求，作者和领域还含 C。",
        "",
        "|分层|数量|R152 正确率 %|主候选正确率 %|R152 检索召回 %|主候选检索召回 %|R152 最低误查|主候选最低误查|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in (*AUTH, *DOM, *TYPES):
        a, b = arms[BASE][s], arms[MAIN][s]
        out.append(
            f"|{s}|{a['n']}|{a['accuracy'] * 100:.2f}|{b['accuracy'] * 100:.2f}|{a['recall'] * 100:.2f}|{b['recall'] * 100:.2f}|{a['min_fp']}|{b['min_fp']}|"
        )
    out += [
        "",
        "## 非检索 480 条中最低误查数",
        "",
        "|召回要求 %|R152|主候选|pos-max|run3 原始|",
        "|---|---:|---:|---:|---:|",
    ]
    for n in range(85, 101):
        out.append(
            f"|{n}|"
            + "".join(
                str(arms[k]["curve"][str(n)]) + "|"
                for k in (BASE, MAIN, "pos-max", "run3")
            )
        )
    out += [
        "",
        "## 同词配对诊断",
        "",
        "|方法|相对顺序正确|排序正确但均不查|排序正确但均查|仅 R 触发|其中 S 被判 C|两句动作全对|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, m in read(D / "pairs.json").items():
        out.append(
            "|"
            + k
            + "|"
            + "".join(
                str(m[x]) + "|"
                for x in (
                    "ordered",
                    "both_below",
                    "both_above",
                    "cross",
                    "skip_as_clarify",
                )
            )
            + str(arms[k]["both"])
            + "|"
        )
    out += [
        "",
        "## 固定其余变量的比较",
        "",
        "左减右，最低误查变化为负表示改善。实际指标包含每臂各自的折外偏置。",
        "",
        "|比较|最低误查数差|最高命中数差|准确率差（点）|检索召回差（点）|误查率差（点）|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, m in res["contrasts"].items():
        out.append(
            f"|{k}|{m['min_fp']:+d}|{m['max_tp']:+d}|{m['accuracy'] * 100:+.2f}|{m['recall'] * 100:+.2f}|{m['fpr'] * 100:+.2f}|"
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (D.parent.parent / "r162-tables.md").write_text(render())
