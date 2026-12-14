"""Generate R25 tables from the verified audit, without tuning any decision."""
from pathlib import Path
import argparse

from compare_consumer_decisions import load


def render(root):
    a=load(root/"results.json")
    controls=load(root/"control.json")["panels"]
    out=["# 第 25 轮　输入干预、单项判断与组合结果","",
         "[结论与限制](decision-diagnostics-2026-12-12.md) · [原始统计](evidence/decision-diagnostics-2026-12-12/results.json)",""]
    def table(head,rows):
        out.extend(["|"+head+"|","|"+"---|"*(head.count("|")+1)])
        out.extend("|"+"|".join(map(str,row))+"|" for row in rows)
        out.append("")
    out.extend(["## 保留多少原始判断", "",
                "去背景、只保留汉字、遮盖汉字均与原始金标比较，衡量失去某类信息后的变化。"
                "两种字符干预都从任务文本出发。表中增减和区间均相对完整输入。按完整家族重采样，区间单位为百分点。",""])
    rows=[]
    for panel,arms in a["views"].items():
        for name,r in arms.items():
            ci=r["interval"]
            bounds="—" if ci["lower"] is None else f'{ci["lower"]*100:.2f} 至 {ci["upper"]*100:.2f}'
            w=r.get("whole")
            whole=f'{w["before"]} → {w["after"]} / {w["total"]}' if w else "—"
            rows.append([panel,{"task":"仅任务","han":"仅汉字","shape":"遮盖汉字"}[name],r["total"],r["distinct_inputs"],
                         r["before"],r["after"],r["gained"],r["lost"],r["same"],bounds,whole])
    table("面板|视图|条数|不同输入|完整正确|干预正确|改对|改错|动作相同|净变化 95% 区间|整题变化",rows)
    out.extend(["## 单独问各项判断", "", "B 为对象唯一，S 为现有材料足够，仅在对象明确时评价 S。"
                "object 是选中哪一个，rule_0、rule_1 分别是两个对象有没有可用规则，valid 是单句是否仍有效。"
                "两序全对指正反序均符合相同语义真值。分项列列出正序按各自真值分组的正确数。",""])
    rows=[]
    for panel,probes in a["probes"].items():
        for name,r in probes.items():
            sub="，".join(f'{k} {z["positive"]}/{z["total"]}' for k,z in r["by_gold"].items())
            rows.append([panel,{"bound":"B","enough":"S"}.get(name,name),r["total"],r["positive"],r["reverse"],
                         r["changed"],r["joint"],sub])
    table("面板|判断|条数|正序正确|反序正确|动作改变|两序全对|按真值分组",rows)
    out.extend(["## F74 组合和 F75 金标替换", "", "direct 是三分类。staged 先判对象再判材料，indexed 按所选对象查对应规则。"
                "true_ 开头的行借用真值，只做错误定位。单项替换与对应组合相比，其余与原三分类相比。"
                "C 为 4 格，N 为 8 格，focus 为 3 条。N 核心是单规则与对象交叉的 4 格。撤销列仅指仅剩失效材料时判为检索。",""])
    for panel,orders in a["panels"].items():
        out.extend(["### "+panel,""])
        rows=[]
        for order,methods in orders.items():
            for method,r in methods.items():
                if order=="reverse" and method=="direct":
                    continue
                rows.append(["固定" if method=="direct" else ("正序" if order=="normal" else "反序"),method,
                             f'{r["after"]}/{r["total"]}',r["baseline"],r["gained"],r["lost"],
                             f'{r["whole"]}/{r["families"]}',r.get("core","—"),
                             r["by_variant"].get("withdrawn_only","—")])
        table("顺序|方法|单条|参照|改对|改错|完整家族|N 核心 /8|撤销 /8",rows)
    out.extend(["## 仅用项目训练集作参照的简单匹配器", "",
                "这些匹配器只看任务。相同文本列对比项目训练文本，不能检测公开模型训练数据。共同错误指与第 24 轮 d3 同一子项都判错。",""])
    rows=[]
    for k,v in controls.items():
        r=v["summary"]
        for method in ("punctuation","trigram"):
            m=r[method]
            rows.append([k,method,r["training"],r["exact"],f'{m["correct"]}/{r["total"]}',
                         f'{m["whole"]}/{m["requests"]}',m["agree"],m["both_wrong"]])
    table("面板|匹配方式|训练条数|相同文本|单项正确|完整请求|与 d3 动作相同|共同错误",rows)
    return "\n".join(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    content=render(args.root)
    with args.output.open("x") as f:
        f.write(content)
