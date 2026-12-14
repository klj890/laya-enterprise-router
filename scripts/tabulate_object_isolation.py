"""Render R26 descriptive counts and timing with all registered controls."""
import argparse
from pathlib import Path
from compare_consumer_decisions import load


def render(root):
    results=load(root/"results.json")
    out=["# 第 26 轮　对象隔离对照表","",
         "[研究报告](object-isolation-2026-12-12.md) · [逐行统计](evidence/object-isolation-2026-12-12/results.json)",""]
    def table(header,values):
        out.extend(["|"+header+"|","|"+"---|"*(header.count("|")+1)])
        out.extend("|"+"|".join(map(str,r))+"|" for r in values)
        out.append("")
    def cost(m,k):
        return round(m[k]["p95_ms"],2) if k in m else "—"
    out.extend(["## N 组的 64 次选择","",
                "full 看完整材料。auto 只给自动筛出的段。oracle 知道原选择段的位置。names 要求一段同时提到两对象。"
                "rules_only 删除已知的选择段。task 只给末问。各方法在锁定对象后都用完整输入的两条规则判断。"
                "干扰翻转在 16 对中越少越好，同时检查两侧都对的数量。单位为条或组。",""])
    nrows,transfer=[],[]
    for order,data in results["orders"].items():
        name="正序" if order=="normal" else "反序"
        for k,r in data["N_dev"]["metrics"].items():
            nrows.append([name,k,r["objects"],r["explicit"],r["unknown"],r["rules"],r["actions"],r["changed"],
                          r["fixed_correct"],r["core"],r["whole"],r["variant"]["withdrawn_only"],
                          cost(r,"serial"),cost(r,"conditional")])
        for panel in ("C_dev","independent"):
            for k,r in data[panel]["metrics"].items():
                c=panel=="C_dev"
                transfer.append([name,panel,k,r["correct"],r["families"] if c else r["whole"],
                                 "—" if c else r["focus"],"—" if c else r["other"],
                                 "—" if c else "/".join(str(r["bins"][j]) for j in "248"),
                                 cost(r,"serial"),cost(r,"conditional")])
    table("顺序|方法|对象 /64|已选 /56|未选 /8|规则 /128|动作 /64|干扰翻转 /16|双对 /16|核心 /8|家族 /8|仅旧规 /8|串行 P95 ms|按需 P95 ms",nrows)
    out.extend(["## 迁移检验","", "direct 为第 24 轮原三分类。其他方法先问对象是否明确，再问材料是否够。"
                "C 有 32 行、8 个家族。独立长有 336 项、72 题，按 2、4、8 项顺序列出整题分桶，每桶 24 道。"
                "焦点与锚点仅在评分后区分。按需路径在对象未确定时停止，原三分类不参与本轮计时。",""])
    table("顺序|面板|方法|单项|完整家族或整题|焦点 /72|锚点 /264|分桶|串行 P95 ms|按需 P95 ms",transfer)
    out.extend(["## 本地冻结编码器","", "单请求，单位为毫秒。首次是各配置首次执行，此前加载和拟合已完成。"
                "峰值为每条请求后读取的驱动已分配量，非进程独占显存。",""])
    traces=[]
    for tag in ("local","local-repeat"):
        for k,arm in load(root/(tag+".json"))["arms"].items():
            m=arm["metrics"]
            traces.append([tag,k,m["objects"],m["rules"],m["actions"],m["changed"],m["fixed_correct"],
                           m["core"],m["whole"],round(1000*arm["warmup"][0],2),
                           round(arm["speed"]["p50_ms"],2),cost(arm,"speed"),round(arm["driver_peak"]/2**30,3)])
    table("进程|方法|对象 /64|规则 /128|动作 /64|翻转 /16|双对 /16|核心 /8|家族 /8|首次|热 P50|热 P95|驱动 GiB",traces)
    return "\n".join(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=render(args.root)
    with args.output.open("x") as f:
        f.write(result)
