"""Render the R27 tables from verified score summaries."""
import argparse
from pathlib import Path
from json import loads


def render(root):
    r=loads((root/"results.json").read_text())
    rows=["# 第 27 轮　任务与背景判断对照表", "",
          "[报告](context-applicability-2026-12-12.md) · [复现过程](context-applicability-procedure-2026-12-12.md) · [逐项结果](evidence/context-applicability-2026-12-12/results.json)",
          "", "## 本地结果", "",
          "native 为 run-3 原生三分类。Q 只读任务。H 有背景便只读背景。T 仅按任务决定是否读背景。G 要求 T 和联合判断都同意。native_G 用同样条件将原生动作改为 H。后三种分流均未使用焦点标记。误跳过只计应检索却选择 skip。", "",
          "|面板|方法|正确项|整题|完整家族|使用 H|误跳过|应澄清却跳过|",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    def add(*items):
        rows.append("|"+"|".join(map(str,items))+"|")
    for key,p in r["panels"].items():
        for name in ("native","Q","H","T","G","native_G"):
            v=p["metrics"][name]
            add(key,name,f'{v["correct"]}/{v["n"]}',f'{v["passed"]}/{v["requests"]}',
                f'{v["complete"]}/{v["families"]}',v["selected"],v["errors"].get("retrieve_skip",0),
                v["errors"].get("clarify_skip",0))
    rows.extend(["","## 独立长子项与整题","",
                 "每桶 24 题。d3 的直接、两问分别标为 direct、full。调用数只计 d3 逻辑单问，不含分流。", "",
                 "|来源|方法|焦点 /72|锚点 /264|总项 /336|2 项题|4 项题|8 项题|整题 /72|全部三题对 /24|d3 调用|",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    def line(origin,k,v,calls):
        add(origin,k,v["focus"]["correct"],v["anchors"]["correct"],v["correct"],
            *(v["bins"][b] for b in ("2","4","8")),v["passed"],v["complete"],calls)
    for k,v in r["panels"]["independent"]["metrics"].items():
        line("Laya",k,v,"—")
    for order,p in r["d3"].items():
        for k,v in p.items():
            line("d3 "+order,k,v["metrics"],v["calls"])
    rows.extend(["","## 独立长配对差","",
                 "上界允许知道金标后在两条指定路径中逐项任选。差值及区间单位为百分点。24 个合成家族有放回抽样，模板重复影响区间解释。", "",
                 "|比较|候选对|新对项|新错项|新对题|新错题|整题差|95% 区间|上界 /72|",
                 "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    def delta(name,pair,d):
        add(name,pair,*[len(d[k]) for k in ("item_gained","item_lost","gained","lost")],
            round(100*d["delta"],2)," 至 ".join(f"{100*x:.2f}" for x in d["interval"]),d["ceiling"])
    for k,pair in (("Q_G","Q、H"),("Q_T","Q、H"),("native_native_G","native、H"),("native_G","native、G"),("native_Q","native、Q")):
        delta(k.replace("_"," → ",1),pair,r["panels"]["independent"]["pairs"][k])
    for order,p in r["d3"].items():
        for k in ("full","T","G"):
            delta(order+" direct → "+k,"direct、full",p[k]["pairs"])
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with args.output.open("x") as f:
        f.write(render(args.root))
