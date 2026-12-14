"""Recreate the human-readable comparison from raw saved results."""

import numpy as np
from r133_input import D, read, MAIN


def render():
    d = read(D / "metrics.json")
    t = read(D / "review.json")["timing"]
    out = [
        "# R142 单次路由全表",
        "",
        "均为 AI 合成开发数据。数值为百分比，双对列为 32 个家族中两条都正确的家族数。R132 旧域为排除争议组后的 6,696 条。run3 和 policy 未回放该旧域。",
        "",
    ]
    for panel, name in [
        ("single", "新单句 112 条"),
        ("history", "新历史 64 条"),
        ("v2validation", "旧 V2 验证 72 条"),
        ("r132", "旧 R132"),
    ]:
        out += [
            "## " + name,
            "",
            "|方法|正确率|检索召回|误触发|澄清召回|漏检数|误检数|"
            + ("双对|" if panel == "history" else ""),
            "|---|" + "---:|" * (7 if panel == "history" else 6),
        ]
        for k, a in d["arms"].items():
            if panel not in a:
                continue
            m = a[panel]
            c = m["cm"]
            out.append(
                "|"
                + k
                + "|"
                + "".join(
                    f"{100 * m[col]:.2f}|"
                    for col in ["accuracy", "recall", "fpr", "clarify"]
                )
                + f"{sum(c[0][1:])}|{c[1][0] + c[2][0]}|"
                + (str(a["both"]) + "|" if panel == "history" else "")
            )
        out += [""]
    out += [
        "## 新单句细分",
        "",
        "|类别|数量|R132|equal-full|v2-full|",
        "|---|---:|---:|---:|---:|",
    ]
    for name in (
        "工程",
        "商务",
        "行政",
        "交付",
        "常识",
        "实时",
        "文本",
        "简称",
        "指代",
        "混写",
        "错字",
        "混合",
        "口语",
    ):
        out.append(
            "|"
            + name
            + "|"
            + str(d["arms"][MAIN][name]["n"])
            + "|"
            + "".join(
                f"{100 * d['arms'][k][name]['accuracy']:.2f}|"
                for k in ("R132", MAIN, "v2-full")
            )
        )
    out += [
        "",
        "## 单题热态分次 p95（毫秒）",
        "",
        "每次测 120 条单句，含 8 条未裁决题。汇总分位数从所有请求计算。",
        "",
        "|方法|第 1 遍|第 2 遍|第 3 遍|汇总|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, a in t.items():
        times = [
            np.quantile([r["ms"] for r in z["rows"] if r["i"] < 120], 0.95)
            for z in read(D / "trials.json")
            if z["key"] == k
        ]
        out.append(
            "|" + k + "|" + "".join(f"{ms:.2f}|" for ms in times + [a["single"]["p95"]])
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (D.parent.parent / "r142-tables.md").write_text(render())
