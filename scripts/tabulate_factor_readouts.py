"""R28 tables from raw-score reconstruction."""
import argparse
from pathlib import Path
import json


def render(root):
    d=json.loads((root/"results.json").read_text())
    lines=["# 第 28 轮　质量与性能全表","",
           "[报告](factor-readouts-2026-12-12.md) · [过程](factor-readouts-procedure-2026-12-12.md) · [逐项结果](evidence/factor-readouts-2026-12-12/results.json)",""]
    def header(name,cols):
        if lines[-1]:
            lines.append("")
        lines.extend(["## "+name,"","|"+cols+"|","|"+"---|"*(cols.count("|")+1)])
    def row(*values):
        lines.append("|"+"|".join(str(round(v,2)) if type(v)==float else str(v) for v in values)+"|")
    header("首次及热测（毫秒）","方法|遍|载入秒|首次|整题 P50|P95|P99|题/s|子项/s|逐项 P50|P95|P99|逐项/s|驱动 GiB|RSS GiB|批量与逐项动作偏差数")
    for k,runs in d["timing"].items():
        for i,v in enumerate(runs):
            t,u=v["requests"],v["items"]
            row(k,i+1,v["load"],v["first_ms"],t["p50_ms"],t["p95_ms"],t["p99_ms"],
                t["per_second"],t["items_s"],*[u[x] if u else "—" for x in ("p50_ms","p95_ms","p99_ms","per_second")],
                v["driver"],v["rss"],str(t["drift"])+"/"+(str(u["drift"]) if u else "—"))
    lines.extend(["","偏差数分别对照同一方案离线评分的 336 个动作。每遍整题 72 次。第一遍另有逐项串行 336 次。中心对照 center 为追加测量。驱动分配与进程 RSS 均为峰值，口径不同，不可相加。"])
    header("按题长统计，每桶 24 道","方法|遍|项数|整题 P50 ms|整题 P95 ms|整题 P99 ms|题/s|项/s")
    for k,runs in d["timing"].items():
        for i,v in enumerate(runs):
            for n,s in v["bins"].items():
                row(k,i+1,n,s["p50_ms"],s["p95_ms"],s["p99_ms"],s["per_second"],s["items_s"])
    header("正文训练端整组留出","正文|折 1|折 2|折 3|折 4|折 5|折 6|正确 /192|整族 /24|漏澄清 /48|误澄清 /144")
    for k,s in d["folds"]["all"].items():
        row(k,*[v[k]["correct"] for v in d["folds"]["individual"]],s["correct"],s["complete"],s["clarify_missed"],s["clarify_extra"])
    header("强制读背景，未用分流","面板|方法|正确项|整族 /8|单侧有规则 /32|仅失效 /8|未选 /8")
    for name in ("C_dev","N_dev"):
        for k,v in d["probes"][name]["metrics"].items():
            row(name,k,f'{v["correct"]}/{v["n"]}',v["complete"],
                *[v[a]["correct"] if a in v else "—" for a in ("one","expired","unknown")])
    header("独立长，焦点和锚点仅用于评分","方案|正确 /336|焦点 /72|锚点 /264|2 项 /24|4 项 /24|8 项 /24|整题 /72|整族 /24|含清单 /30|其余 /42")
    for k,v in d["panels"]["independent"]["metrics"].items():
        rep=d["repetition"]["arms"][k]
        row(k,v["correct"],v["focus"]["correct"],v["anchors"]["correct"],
            *[v["bins"][str(n)] for n in (2,4,8)],v["passed"],v["complete"],rep["contains"],rep["other"])
    header("六个面板的全部交叉对照","面板|正文_背景|正确项|整题|整族|漏澄清|误澄清|应检索却跳过|需澄清却跳过")
    for k,v in d["panels"].items():
        for name,s in v["metrics"].items():
            row(k,name,f'{s["correct"]}/{s["n"]}',f'{s["passed"]}/{s["requests"]}',
                f'{s["complete"]}/{s["families"]}',s["clarify_missed"],s["clarify_extra"],
                s["errors"].get("retrieve_skip",0),s["errors"].get("clarify_skip",0))
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    with a.output.open("x") as out:
        out.write(render(a.root))
