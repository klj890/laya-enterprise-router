"""R41–46 report tables derived from already frozen predictions and traces."""

from collections import Counter
from r41_cases import (
    EV,
    ROOT,
    read,
    save,
    route,
    require,
    group,
    requests,
    flatten,
)
from r31_coverage import OUT
from r46_lock import verify
import sys
import numpy as np

R = EV / "r46"
sources = ["A", "B"]
scripts = ROOT / "scripts"
lines = []


def add(*cells):
    lines.append("|" + "|".join(str(c) for c in cells) + "|")


def table(title, header):
    lines.extend(["", "## " + title, ""])
    add(*header.split())
    add(*["---"] * len(header.split()))


def quality():
    meta = {s: read(R / (s + "-metrics.json")) for s in sources}
    stats = read(R / "comparisons.json")["stats"]
    audit = read(R / "quality-audit.json")
    lines.extend(
        [
            "# 第 46 轮质量附表",
            "",
            "[主报告](r41-r46-rule-validity.md) · [确认统计](evidence/r46/comparisons.json) · [从概率复算的错误案例](evidence/r46/quality-audit.json)",
            "",
            "以下是合成开发确认。A、B 既用于来源也用于读出时，读出写在连接号后。C 只有三类，其跳过不能拆成直接回答与实时工具。其余模型主分数为四类执行。双侧每源 256，八项每源 64 题、512 子项。F 读整块，L 词面，S 最多两段，one 最多一段，O 作者给段，N 无历史。quarter 仅用第一折训练。",
        ]
    )
    table(
        "分来源、种子与全部对照",
        "来源 方案 双侧 四格 有效 失配 等义双对 真切换 等义不变 平均I 平均Drel 八项逐项 八项整题 八项路由全对",
    )
    for s, m in meta.items():
        for k, r in sorted(m["metrics"].items()):
            q = r["quad"]
            p = r["panels"]["w8"]
            add(
                s,
                k,
                *[
                    q[n]
                    for n in (
                        "both",
                        "all4",
                        "direct",
                        "retrieve",
                        "sham",
                        "switch",
                        "stable",
                    )
                ],
                round(q["interaction"] / 256, 3),
                round(q["direction"] / 256, 3),
                p["correct"],
                p["exact"],
                p["route_exact"],
            )
    table(
        "配对效应与护栏",
        "比较 终点 变化百分点 家族95%区间 方向增/减 涉争议族 争议最坏至最好",
    )
    for key, measures in stats.items():
        for m, r in measures.items():

            def pct(v):
                return f"{v * 100:.2f}"

            def rng(v):
                return " 至 ".join(map(pct, v))

            add(
                key,
                m,
                pct(r["delta"]),
                rng(r["ci"]),
                f"{r['wins']}/{r['losses']}",
                r["disputes"],
                rng(r["worst_best"]),
            )
    lines.append(
        "\n方向增减按家族指标变大或变小计，误跳上升为坏。争议界将涉及任一相关分歧的整族变化置于 [−1,1]，是保守敏感性范围。区间未消除模板相关性。未完成只指投影与打分层，依赖压力和后端执行另列。"
    )
    table(
        "八项取证与压力层",
        "来源 筛选器 片段集合准确 无段误选 必要片段全选 仅错段 多段必选全召回",
    )
    for s, m in meta.items():
        for k, d in m["evidence"].items():
            a = d["w8"]
            b = d["multi_required"]
            add(
                s,
                k,
                str(a["exact"]) + "/512",
                str(a["false"]) + "/" + str(a["empty"]),
                str(a["covered"]) + "/" + str(a["positive"]),
                a["wrong_only"],
                str(b["covered"]) + "/" + str(b["positive"]),
            )
    lines.append(
        "\n此表保留原始按字符串回映射段号的口径。A 有 9 题包含字面完全相同的两段，造成 L 和 O 歧义。按 L 首次选择下标复算，A、B 精确命中分别为 "
        + str(audit["A"]["exact_first_matching_L"]["exact"])
        + "、"
        + str(audit["B"]["exact_first_matching_L"]["exact"])
        + "。O 按作者给的集合编号定义恒等于 100%，不能作为模型成绩。"
    )
    table(
        "八项校准与错误分布，主种子",
        "来源 方案 层级 NLL Brier ECE 误跳/192 误追问/384 错0至8项题数",
    )
    for s, m in meta.items():
        for k in (
            "F-A42",
            "F-M42",
            "L-C42",
            "L-A42",
            "S-A42",
            "L-M42",
            "S-M42",
            "O-M42",
        ):
            r = m["metrics"][k]["panels"]["w8"]
            cm = r["route_confusion"]
            for level in ("probability", "route_probability"):
                if level not in r:
                    continue
                p = r[level]
                add(
                    s,
                    k,
                    "三类" if level == "route_probability" or k == "L-C42" else "四类",
                    *[round(p[a], 4) for a in ("nll", "brier", "ece")],
                    cm.get("retrieve>skip", 0),
                    cm.get("retrieve>clarify", 0) + cm.get("skip>clarify", 0),
                    ", ".join(str(r["wrong"].get(str(j), 0)) for j in range(9)),
                )
    lines.append(
        "\n概率分数按请求等权。四类 ECE 用最大单类概率，执行先合并跳过再从中选子类，两者可能不同。路由错误分母和错项分布在同一方案的两行复用，分布按原有输出层。十桶原始计数及频率见 [A](evidence/r46/A-metrics.json) 和 [B](evidence/r46/B-metrics.json)。"
    )
    fam = [read(R / (s + "-families.json")) for s in sources]
    table(
        "固定项保持与变化，主种子",
        "方案 假变化保持 恢复目标 恢复双对 恢复固定项保持 双变化目标 双变化固定项保持 逆序保持 相似干扰保持 等长干扰保持",
    )
    for k in ("F-A42", "F-M42", "L-C42", "L-A42", "S-M42", "O-M42"):
        ff = [t for x in fam for t in x[k]["system"].values()]
        add(
            k,
            *[
                f"{sum(t[j] for t in ff) / len(ff):.2%}"
                for j in (
                    "sham_keep",
                    "recover_target",
                    "recover_pair",
                    "recover_keep",
                    "multi_target",
                    "multi_keep",
                    "reverse_keep",
                    "near_keep",
                    "filler_keep",
                )
            ],
        )
    lines.append(
        "\n保持包含原本判断错误且未改动的任务。双对须原值和新值全对。逆序改变材料顺序，未改变问题位置。"
    )
    table(
        "压力层和错段误跳，主种子",
        "来源 方案 共用 互补 撤销 冲突 应查误跳 仅选错段并误跳 不适用值误跳 缺用户条件误跳",
    )
    supplements = {}
    for s in sources:
        req = requests(s)
        rows = flatten(req)
        ids = group(range(len(rows)), lambda i: rows[i]["request"])
        ambiguities = {
            uid for uid, _, _, _ in read(R / (s + "-agreement.json"))["disagreements"]
        }
        flags = {r["id"]: r["case"] for r in req if r["kind"] == "pressure"}
        sel = read(R / (s + "-selector.json"))["selected"]["S"]
        from audit_rule_validity import decode, choose

        with np.load(R / (s + "-prob.npz"), allow_pickle=False) as store:
            for k in ("L-A42", "L-C42", "L-M42", "S-A42", "S-M42"):
                acts = decode(store[k])
                field = "action" if k == "L-C42" else "execution"
                hit = [t == r[field] for t, r in zip(acts, rows, strict=True)]
                cases = Counter(
                    case for uid, case in flags.items() if all(hit[i] for i in ids[uid])
                )
                counts = Counter()
                for i, r in enumerate(rows):
                    if r["kind"] != "system" or r["width"] != 8:
                        continue
                    if r["request"] in ambiguities:
                        counts["disputed_tasks"] += 1
                    else:
                        counts["uncontested_hits"] += hit[i]
                    if route(acts[i]) != "skip":
                        continue
                    counts[r["factor"]] += 1
                    if r["action"] != "retrieve":
                        continue
                    counts["mis_skip"] += 1
                    chosen = choose(r["q"], r["h"])
                    ix = (
                        sel[i]
                        if k[0] == "S"
                        else [r["frags"].index(chosen)]
                        if chosen in r["frags"]
                        else []
                    )
                    if ix and not set(ix) & set().union(*r["sets"]):
                        counts["wrong_only"] += 1
                supplements[s + "-" + k] = dict(counts)
                add(
                    s,
                    k,
                    *[
                        str(cases[j]) + "/4"
                        for j in ("shared", "complement", "revoke", "conflict")
                    ],
                    counts["mis_skip"],
                    counts["wrong_only"],
                    counts["invalid"],
                    counts["ambiguous"],
                )
    lines.append(
        "\n共用至冲突均按整题标签全对，接口未验证跨项依赖执行，32 族完整执行均记未完成。后四列只算八项主面板。误跳仅说明选错路由，未生成答案，无法推断实际采用旧值。"
    )
    save(R / "risk-slices.json", supplements)
    (ROOT / "reports/r46-quality-tables.md").write_text("\n".join(lines) + "\n")


def speed():
    times = read(R / "timing-audit.json")
    short = {r["request"]: r["action"] for r in read(OUT / "development.json")["short"]}
    require(len(short) == 240, "short volume")
    rows = {}
    lines.extend(
        [
            "# 第 45–46 轮时延与执行核验",
            "",
            "[主报告](r41-r46-rule-validity.md) · [逐遍时延审核](evidence/r46/timing-audit.json)",
            "",
            "LA 为词面筛选与加法读出，SM 为学习选段与乘积读出。进程内并发 1，CPU 两线程，MPS FP32。加载与首次请求分开，每进程首次后另预热四条。热分位数用最近秩。显存列是请求后驱动分配最大读数，统一内存下不能与进程内存相加。",
        ]
    )
    table(
        "独立进程",
        "运行 加载秒 首次ms 热请求 进程峰值MiB 驱动最大MiB 投影或失败 动作不一致 最大概率差",
    )
    for phase, g in times.items():
        for key, t in g.items():
            add(
                phase + "/" + key,
                round(t["load"], 3),
                round(t["cold_first"], 2),
                t["n"],
                round(t["peak"] / 2**20, 1),
                round(t["driver"] / 2**20, 1),
                t["projection_or_failure"],
                len(t["changes"]),
                format(t["max_prob_delta"], ".3g"),
            )
    table(
        "各档热测",
        "进程 档位 n P50ms P95ms P99ms 最大ms 请求每秒 编码行 真实token 补齐后token",
    )
    for phase, g in times.items():
        for key, t in g.items():
            for w in ["1", "2", "4", "8", "short"]:
                if w not in t["panels"]:
                    continue
                q = t["panels"][w]
                add(
                    phase + "/" + key,
                    w,
                    q["n"],
                    *[round(y, 2) for y in q["quantiles"]],
                    round(q["qps"], 2),
                    *q["rows_tokens_padded"],
                )
    lines.append(
        "\n开发期每档 16 条，只用于核对合批策略。主确认两来源合计每遍 1,920 条系统请求，另 240 条原短请求，共 6 个进程。吞吐按该档总热延迟倒数计算。"
    )
    table(
        "最坏 P95 与旧短集回放",
        "方案 1项 2项 4项 8项 旧短 四档达标 旧短三路正确 旧短检索召回 旧短跳过召回 旧短澄清召回",
    )
    for arm in ["LA", "SM"]:
        reps = [t for k, t in times["confirm"].items() if k.startswith(arm)]
        worst = {
            w: max(t["panels"][w]["quantiles"][1] for t in reps)
            for w in ["1", "2", "4", "8", "short"]
        }
        valid = {
            w: worst[w] <= budget
            for w, budget in zip("1248", (60, 125, 245, 760), strict=True)
        }
        byrep = []
        for j in range(3):
            raw = read(R / f"{arm}-reuse-{j}.json")
            hits = Counter()
            for r in raw["hot"]:
                if r["panel"] != "short":
                    continue
                target = short[r["id"]]
                action = (
                    route(r["actions"][0])
                    if r["actions"] and r["aligned"]
                    else "unsupported"
                )
                hits[target + ">" + action] += 1
            byrep.append(dict(hits))
        rows[arm] = dict(worst=worst, passed=valid, short=byrep)
        totals = Counter(short.values())
        correct = {y: byrep[0].get(y + ">" + y, 0) for y in totals}
        add(
            arm,
            *[round(x, 2) for x in worst.values()],
            "通过" if all(valid.values()) else "未通过",
            str(sum(correct.values())) + "/240",
            *[f"{correct[y]}/{totals[y]}" for y in ("retrieve", "skip", "clarify")],
        )
    lines.append(
        "\n旧短集只算首次遍次的 240 个不同请求。未执行后端工具或知识库。在线动作与离线动作差异逐遍保留，不用热请求重复次数放大质量分母。"
    )
    save(R / "latency-summary.json", rows)
    (ROOT / "reports/r46-timing-tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    verify()
    if sys.argv[1] == "quality":
        quality()
    else:
        speed()
