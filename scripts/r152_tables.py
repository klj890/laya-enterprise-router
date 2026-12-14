"""Render arm comparisons including all fixed negative results."""

from r143_data import D, MAIN, BASE, PANELS, read


def render():
    res = read(D / "metrics.json")
    stats = res["arms"]
    fit = read(D / "fit.json")
    out = [
        "# R152 三路决策与排序全表",
        "",
        "R、S、C 为检索、跳过、澄清。按开发标签计算的最低误查数和最多命中数分别以召回至少 95%、误触发不超过 10% 为条件。策略列只有硬动作，省略排序界。zero 表示不加训练折外偏置。V2 指旧自然语料岭回归对照。",
        "",
        "## 训练折外与全量求解",
        "",
        "|方案|偏置|V2 正确率 %|V3 正确率 %|最差来源缺口|延长求解改变的训练动作|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, r in fit["selected"].items():
        out.append(
            f"|{k}|{r['bias']:.2f}|{100 * r['v2']['accuracy']:.2f}|{100 * r['v3']['accuracy']:.2f}|{r['max_gap']:.4f}|{read(D / 'continuation.json')[k]['changes']}|"
        )
    for s, name in zip(
        (*PANELS, "Clay", "Reed"),
        (
            "新单句",
            "新历史",
            "R142 单句",
            "R142 历史",
            "V2 验证",
            "R132 材料",
            "R112 全体",
            "R112 Clay",
            "R112 Reed",
        ),
        strict=True,
    ):
        t = stats[MAIN][s]
        out += [
            "",
            f"## {name}，{t['positives']} 条应查，{t['negatives']} 条无需查",
            "",
            "|方案|正确率 %|检索召回 %|误触发 %|澄清召回 %|漏检|误检|最低误查|最多命中|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, d in stats.items():
            if s not in d:
                continue
            m = d[s]
            c = m["cm"]
            bound = f"{m['min_fp']}|{m['max_tp']}|" if k != "policy" else "—|—|"
            out.append(
                "|"
                + k
                + "|"
                + "".join(
                    f"{100 * m[col]:.2f}|"
                    for col in ("accuracy", "recall", "fpr", "clarify")
                )
                + f"{sum(c[0][1:])}|{c[1][0] + c[2][0]}|"
                + bound
            )
    out += [
        "",
        "## 新单句按类别和领域拆分",
        "",
        "类型与真值组成有关，各类分母不同。",
        "",
        "|类别|数量|R142 正确率 %|主候选正确率 %|主候选漏检|主候选误检|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, t in stats[MAIN].items():
        if s in (*PANELS, "Clay", "Reed", "unknown", "double"):
            continue
        c = t["cm"]
        out.append(
            f"|{s}|{t['n']}|{100 * stats[BASE][s]['accuracy']:.2f}|{100 * t['accuracy']:.2f}|{sum(c[0][1:])}|{c[1][0] + c[2][0]}|"
        )
    out += [
        "",
        "## 固定其余因素的单句差异",
        "",
        "比较 equal 对 pool、hard 对 plain、rank 对 ce。正确数包含各自训练折外偏置。最低误查数不受统一偏置影响，负值表示改善。",
        "",
        "|改变因素|改变后的组合|最低误查数变化|正确数变化|",
        "|---|---|---:|---:|",
    ]
    for factor, rows in res["effects"].items():
        for k, d in rows.items():
            out.append(
                f"|{factor}|{k}|{round(90 * d['single']['low']):+d}|{round(138 * d['single']['accuracy']):+d}|"
            )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (D.parent.parent / "r152-tables.md").write_text(render())
