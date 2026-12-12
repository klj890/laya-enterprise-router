"""R24 tables from local audits, independent run IDs and llama.cpp telemetry."""
import argparse
import json
from pathlib import Path
import re

from compare_consumer_decisions import load, verified
from consumer_panel import SIZES
from run_consumer_decisions import require


def server_check(text, rows):
    cached = re.findall(r"cached n_tokens = (\d+),", text)
    released = re.findall(r"stop processing: n_tokens = (\d+), truncated = (\d+)", text)
    require("offloaded 33/33 layers to GPU" in text and "CUDA0" in text, "Offload")
    require(len(cached) == len(released) == len(rows) and set(cached) == {"0"}, "Prompt reuse")
    for (n, truncated), row in zip(released, rows, strict=True):
        require(int(n) == row["tokens"] and 0 < int(n) <= 4096 and int(truncated) == 0
                and row["truncated"] is False, "Server token/truncation mismatch")


def frac(row, num="correct"):
    return f'{row[num]}/{row["total"]}'


def render(root):
    comparison = load(root/"comparison.json")
    out = ["# 第 24 轮　逐配置复核表", "",
           "[研究报告](consumer-decisions-2026-12-12.md) · [配对结果](evidence/consumer-decisions-2026-12-12/comparison.json)",
           "", "A、B 为同一配置的两次独立进程。质量表只使用 A。Laya 在 MPS 和 L4 均为 FP32，Kev 为 BF16，d3-flash 为 IQ4_XS。"
           "每次 5 条预热含首次调用，随后按原顺序重跑 1,518 条。速率只含短请求热调用。峰值为 MPS 驱动分配或全卡 100 ms 采样。", ""]
    def table(header, rows):
        out.extend(["|" + header + "|", "|" + "---|"*(1+header.count("|"))])
        out.extend("|" + "|".join(map(str, row)) + "|" for row in rows)
        out.append("")

    hot, main, quality, bins, pairs, costs = [], {}, [], [], [], []
    for name in ("laya-mps", "laya-l4", "kev-l4", "flash-l4"):
        for suffix, trial in (("", "A"), ("-repeat", "B")):
            key = name + suffix
            record = load(root/key/"run.json")
            preds = verified(root, key)
            if key.startswith("flash"):
                server_check((root/key/"server.txt").read_text(), record["warmup"] + preds)
            report = load(root/(key+"-audit.json"))
            panels, peak = report["panels"], report["peak"]
            speed = panels["short"]["latency"]
            mem = peak.get("gpu_used_bytes", peak.get("mps_driver"))
            hot.append([name, trial, f'{record["import_seconds"]:.3f}', f'{record["load_seconds"]:.3f}',
                        f'{1000*record["warmup"][0]["seconds"]:.2f}',
                        *[f'{speed[m]:.2f}' for m in ("p50_ms", "p95_ms", "p99_ms", "per_second")],
                        f'{mem/2**30:.3f}', f'{record["wall_seconds"]:.2f}'])
            if not suffix:
                main[name] = panels
            costs.append([name, trial, sum(p["valid"] for p in panels.values()),
                          sum(p["errors"] for p in panels.values()), sum(p["truncated"] for p in panels.values()),
                          f'{peak["rss_max_bytes"]/2**30:.3f}',
                          *[f'{peak[k]/2**30:.3f}' if k in peak else "—"
                            for k in ("cuda_peak_allocated", "cuda_peak_reserved")],
                          *[f'{b-mem/2**30:.3f}' if "gpu_used_bytes" in peak else "—" for b in (8, 12)]])
        for k, p in main[name].items():
            rates = p["metrics"]
            nums = [f'{rates[m]["numerator"]}/{rates[m]["denominator"]}' for m in
                    ("retrieve_recall", "skip_correct", "clarify_recall", "nonrag_rag_misfire")]
            quality.append([name, k, frac(p), *nums, f'{p["brier"]:.4f}', f'{p["nll"]:.4f}'])
            if "whole" in p:
                buckets = p["whole"]["bins"]
                bins.append([name, k, frac(p["whole"]), *[frac(buckets[b]) for b in "248"],
                             *[f'{buckets[b]["serial"]["p95_ms"]:.1f}' for b in "248"]])
        v = main[name]
        pairs.append([name, frac(comparison["triples"][name]), frac(v["binding"]["families"], "whole"),
                      *[frac(v["free"]["pairs"][k], "both") for k in ("switch", "stable")],
                      *[frac(v[k]["families"], f) for k in ("C_dev", "N_dev") for f in ("grid", "whole")]])
    out.extend(["## 资源与延迟", ""])
    table("配置|次|导入 s|载入 s|首次 ms|P50 ms|P95 ms|P99 ms|条/s|峰值 GiB|运行 s", hot)
    out.extend(["d3 的加载包括子进程启动至就绪，导入列为 0。其 RSS 只统计 Python 客户端。两列余量按全卡采样计算，单位均为 GiB。", ""])
    table("配置|次|有效|错误|截断|RSS|Torch 分配|Torch 预留|8 GiB 余量|12 GiB 余量", costs)
    out.extend(["## F70 和 F71", "", "前三类列为各自金标内的正确数，误触发为非检索中预测检索的数量。", ""])
    table("配置|面板|严格正确|检索|跳过|澄清|误触发|Brier|NLL", quality)
    out.extend(["## 整题及 F72 串行投影", "", "P95 单位为毫秒，未计拆分和调度。", ""])
    table("配置|面板|整题|2 项|4 项|8 项|2 项 P95|4 项 P95|8 项 P95", bins)
    out.extend(["## 历史对照与 F69 四格", "", "每格均要求组内全部答对。N 完整家族还包含额外变体。", ""])
    table("配置|绑定三联|绑定家族|切换对|稳定对|C 四格|C 家族|N 四格|N 家族", pairs)
    out.extend(["## 同输入配对变化", "", "以后一配置减前一配置，单位为百分点。增加和减少为条数，误触发增加表示退步。"
                "95% 区间按家族重采样，支持不足或退化时留空。其余面板见配对 JSON。", ""])
    effects = []
    for key, panels in comparison["pairs"].items():
        for panel, metric in (("short","correct"), ("short","false_retrieve"), ("long","whole"),
                              ("independent","whole"), ("free","correct")):
            c = panels[panel][metric]
            ci = c["interval"]
            bounds = "—" if ci["lower"] is None else f'{100*ci["lower"]:.2f} 至 {100*ci["upper"]:.2f}'
            effects.append([key, panel, metric, c["total"], c["gained"], c["lost"],
                            f'{100*ci["estimate"]:.2f}', bounds])
    table("比较|面板|事件|总数|增加|减少|净变化|95% 区间", effects)
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = render(args.root)
    with args.output.open("x") as out:
        out.write(result)
