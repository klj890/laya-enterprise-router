"""R92 replay and summary tables, checking every joint primary result from probabilities."""

from itertools import product
from math import comb
from statistics import mean
import numpy as np
from r84_role import D, ROOT, read, write, sha, load, check, OLD, NEW
from r52_evaluate import SEEDS


def action(p):
    r, d, t, c = p.T
    assert p.shape[1] == 4 and np.isfinite(p).all() and np.allclose(r + d + t + c, 1)
    return np.where(
        r >= np.maximum(d + t, c), 0, np.where(c > d + t, 3, np.where(d >= t, 1, 2))
    )


def audit(summary):
    for lock in ("design", "lock"):
        for path, h in read(D / (lock + ".json")).items():
            assert sha(ROOT / path) == h
    assert check() == read(D / "review.json")
    data = load()
    rs = data["role"]
    fam = sorted({r["family"] for r in rs})
    inds = {r["id"]: i for i, r in enumerate(rs)}
    assert len(inds) == 5312 and len(fam) == 64

    def ids(keys):
        return np.array([[inds[f + "/" + k] for k in keys] for f in fam])

    a = ids(
        [
            s + "/" + q + "/mention"
            for s in ("bare", "header")
            for q in ("s0", "s1", "l0", "l1")
        ]
    )
    b = ids(["bare/s1/valid", "swap/s1/valid"])
    c = ids(["ref/ref/" + h for h in ("none", "one", "two")])
    align = {}
    omit = {d[0].split("/")[0] for d in check()["disputes"]}
    omit.update(read(D / "boundaries.json").values())
    keep = [f not in omit for f in fam]
    with np.load(D / "role-p.npz") as f:
        assert len(f) == len(summary) == 45
        for k, p in f.items():
            t = action(p)
            vals = dict(
                A=(t[a] == [0, 0, 2, 2] * 2).all(1),
                B=(t[b] == [1, 0]).all(1),
                ref=(t[c] == [3, 2, 3]).all(1),
            )
            for name, v in vals.items():
                assert sum(v) == summary[k]["role"][name]
                if sum(keep):
                    assert sum(v[keep]) == summary[k]["role"]["sensitivity"][name]
            align[k] = vals
    paired = read(D / "paired.json")
    for seed in SEEDS:
        for ep in ("A", "B", "ref"):
            x, y = [align[k[:-2] + str(seed)][ep] for k in (OLD, NEW)]
            w = int((~x & y).sum())
            loss = int((x & ~y).sum())
            exact = min(
                1,
                2 ** (1 - w - loss)
                * sum(comb(w + loss, j) for j in range(min(w, loss) + 1)),
            )
            result = paired[str(seed)]["role_" + ep]
            assert (w, loss, exact) == (result["won"], result["lost"], result["p"])
    replay = {}
    for part in set(data) - {"role"}:
        name = part + "-p.npz"
        with np.load(D / name) as f, np.load(D.parent / "r82" / name) as prior:
            replay[part] = [
                int((action(f[k]) != action(prior[k])).sum())
                for k in [OLD[:-2] + str(s) for s in SEEDS]
            ]
    timing = read(D / "latency.json")
    gates = {}
    for ep in ("A", "B"):
        item = "role_" + ep
        gates[ep] = (
            paired["42"][item]["p"] < 0.05
            and paired["42"][item]["delta"] >= 0.1
            and all(x[item]["delta"] > 0 for x in paired.values())
            and all(
                summary[NEW]["role"]["source"][s][ep]
                > summary[OLD]["role"]["source"][s][ep]
                for s in ("Ash", "Bay")
            )
        )
    old, new = summary[OLD], summary[NEW]
    gates["material"] = new["role"]["bare_material"] > old["role"]["bare_material"]
    gates["ref"] = new["role"]["ref"] > old["role"]["ref"]
    gates["regression"] = (
        all(
            (new["reg"]["factor"][k] - old["reg"]["factor"][k]) / n >= -0.03
            for k, n in (("tool", 96), ("ambiguous", 192))
        )
        and (new["reg"]["buckets"]["8"][2] - old["reg"]["buckets"]["8"][2]) / 768
        >= -0.03
        and (new["prior"]["q_plain"] - old["prior"]["q_plain"]) / 96 >= -0.03
        and new["reg"]["exact"] >= old["reg"]["exact"]
    )
    gates["time"] = all(
        v["1"]["ms"][1] <= 75
        and v["8"]["ms"][1] <= 100
        and not any(
            v[str(w)][key]
            for w in (1, 2, 4, 8)
            for key in ("drift", "failed", "calls_wrong")
        )
        for v in timing[NEW]
    )
    write(
        D / "audit.json",
        dict(
            gates=gates,
            passed=all(gates.values()),
            paired_p=max(paired["42"]["role_" + ep]["p"] for ep in ("A", "B")),
            rows={k: len(v) for k, v in data.items()},
            predictions=sum(len(v) for v in data.values()) * len(summary),
            replay=dict(sorted(replay.items())),
            sensitivity_n=sum(keep),
            hot=sum(
                v[str(w)]["n"] for r in timing.values() for v in r for w in (1, 2, 4, 8)
            ),
        ),
    )


def vector(x):
    z = x["role"]
    return [
        *[
            z[n]
            for n in (
                "A",
                "B",
                "B0",
                "ref",
                "bare_material",
                "bare_static",
                "bare_live",
                "bare_false_tool",
                "bare_false_direct",
                "header_same",
                "header_joint",
                "tail_joint",
                "han_joint",
            )
        ],
        x["prior"]["q_plain"],
        x["reg"]["tool"],
        x["reg"]["factor"]["ambiguous"],
        x["reg"]["buckets"]["8"][2],
        x["reg"]["exact"],
    ]


def main():
    summary = read(D / "summary.json")
    audit(summary)
    lines = [
        "# R92　角色、材料和指代全表",
        "",
        "[主报告](r83-r92-role.md) · [逐配置记录](evidence/r92/summary.json) · [配对统计](evidence/r92/paired.json) · [原始计时](evidence/r92/timing.json)",
        "",
    ]

    def table(title, header, items):
        lines.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(header.split()) + "|",
                "|" + "---|" * len(header.split()),
            ]
        )
        for row in items:
            assert len(row) == len(header.split())
            lines.append(
                "|"
                + "|".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in row)
                + "|"
            )
        lines.append("")

    header = "模型 A B B无词 指代三态 有词四态 静态 动态 误工具 错直接 头一致 头双对 尾双对 中文双对 旧四态 旧工具 旧澄清 旧逐项 旧整题"
    lines.extend(
        [
            "前五项各 64 族，静态、动态、静态误工具各 512 项，应查错直接 384 项。四类保持指标各 1,024 对。末五项分别以 96、96、192、768、96 为分母。误工具和错直接越低越好。raw 保留原始头部，erase 在去掉头部后再删除字母加数字的编号。",
            "",
        ]
    )
    table("全部路径", header, [[k, *vector(v)] for k, v in sorted(summary.items())])
    effects = {}
    axes = [
        ("repeat", "roles", "consistent"),
        ("shared", "split"),
        ("plain", "restore"),
        tuple(map(str, SEEDS)),
    ]
    for axis, before, after in [
        (0, "repeat", "roles"),
        (0, "roles", "consistent"),
        (1, "shared", "split"),
        (2, "plain", "restore"),
    ]:
        pairs = []
        for ks in product(*axes):
            if ks[axis] != before:
                continue
            other = list(ks)
            other[axis] = after
            left, right = "-".join(ks), "-".join(other)
            pairs.append(
                [
                    left,
                    right,
                    [
                        b - a
                        for a, b in zip(
                            vector(summary[left]), vector(summary[right]), strict=True
                        )
                    ],
                ]
            )
        effects[before + "→" + after] = dict(
            n=len(pairs),
            mean=[mean(v) for v in zip(*(p[2] for p in pairs))],
            pairs=pairs,
        )
    write(D / "effects.json", effects)
    table(
        "逐因素平均计数差，匹配其余配置",
        header,
        [[k, *v["mean"]] for k, v in effects.items()],
    )
    items = []
    for k, ts in read(D / "latency.json").items():
        for v in ts:
            for w in ("1", "2", "4", "8"):
                r = v[w]
                items.append(
                    [
                        k,
                        v["rep"] + 1,
                        w,
                        r["n"],
                        v["first"],
                        *r["ms"],
                        r["qps"],
                        r["correct"],
                        r["drift"],
                        r["failed"],
                        r["calls_wrong"],
                    ]
                )
    table(
        "热时延与吞吐，首题为同遍共用，时间单位毫秒",
        "模型 遍 宽 n 首题 P50 P95 P99 请求每秒 整题正确 动作差 未对齐 调用异常",
        items,
    )
    (ROOT / "reports/r92-tables.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
