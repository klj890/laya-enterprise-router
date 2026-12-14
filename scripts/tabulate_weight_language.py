"""R29 per-condition and per-run tables."""
import argparse
import json
from pathlib import Path


def render(root):
    r=json.loads((root/"results.json").read_text())
    lines=["# 第 29 轮　语料、准确率与性能全表","",
           "[研究报告](weight-language-2026-12-12.md) · [过程与复算](weight-language-procedure-2026-12-12.md) · [逐项结果](evidence/weight-language-2026-12-12/results.json)",""]
    def header(label,cols):
        lines.extend(["","## "+label,"","|"+cols+"|","|"+"---|"*(cols.count("|")+1)])
    def row(*items):
        lines.append("|"+"|".join(str(round(i,2)) if type(i)==float else str(i) for i in items)+"|")
    q=r["quality"]
    header("模板留组六折，每折 32 项","正文|折 1|折 2|折 3|折 4|折 5|折 6|合计 /192|完整家族 /24|漏澄清 /48|误澄清 /144")
    for k,s in q["cv"].items():
        row(k,*[v[k]["correct"] for v in q["folds"]],s["correct"],s["complete"],s["clarify_missed"],s["clarify_extra"])
    header("旧开发面板，三者共用 Joint","面板|正文|正确项|整题|完整家族|应查却跳过|漏澄清|误澄清|含清单 /30|其余 /42")
    for name,d in q["panels"].items():
        for k,v in d["metrics"].items():
            row(name,k,f'{v["correct"]}/{v["n"]}',f'{v["passed"]}/{v["requests"]}',f'{v["complete"]}/{v["families"]}',
                v["errors"].get("retrieve_skip",0),v["clarify_missed"],v["clarify_extra"],v.get("contains","—"),v.get("other","—"))
    lang=r["language"]
    names=dict(clean="原句",typo="中文错字",spoken="口语乱序",mixed="中英混合",mixed_typo="混合带错拼",
               missing="缺参",mixed_missing="混合缺参",broken="严重错乱",restored="历史补回")
    header("每种语言条件 12 条","模型|条件|正确 /12|相对原句改变动作|由对变错|由错变对|预测检索|预测跳过|预测澄清")
    for k,m in lang["metrics"].items():
        for kind,v in m["by_kind"].items():
            stable=kind in list(names)[:5]
            row(k,names[kind],v["correct"],*[v[a] if stable else "—" for a in ("flip","lost","gained")],
                *[sum(n for key,n in v["matrix"].items() if key.endswith("_"+a)) for a in ("retrieve","skip","clarify")])
    lines.extend(["","末三类信息不足的输入与原句目标不同。恢复历史相对缺参条件，另计成对成功。以下每行按原句、中文错字、口语乱序、中英混合、混合带错拼、缺参、混合缺参、严重错乱、历史补回依次列出。K 检索，S 跳过，C 澄清。"])
    header("逐个场景的九次动作","家族|期望|run-3|Q|Center|W")
    alphabet=dict(retrieve="K",skip="S",clarify="C")
    for i in range(0,108,9):
        g=lang["rows"][i:i+9]
        row(g[0]["family"],*["".join(alphabet[x[k]] for x in g) for k in ("gold","native","Q","Center","W")])
    header("固定 W 的整题性能，延迟单位 ms","调度|遍|加载秒|首次|P50|P95|P99|题/s|项/s|前向|序列|驱动 GiB|RSS GiB|动作差|分流差")
    for arm,runs in r["timing"].items():
        for i,v in enumerate(runs):
            a=v["hot"]
            row(arm,i+1,v["load"],v["first"],a["p50_ms"],a["p95_ms"],a["p99_ms"],a["per_second"],
                a["items_s"],a["calls"],a["sequences"],v["driver"],v["rss"],a["drift"]["action"],a["drift"]["gate"])
    header("单项与分桶，延迟单位 ms","调度|遍|项数|样本|P50|P95|P99|题/s|项/s|前向|序列")
    for arm,runs in r["timing"].items():
        for i,v in enumerate(runs):
            for n,m in {"1":v["items"],**v["buckets"]}.items():
                if m:
                    row(arm,i+1,n,m["n"],m["p50_ms"],m["p95_ms"],m["p99_ms"],m["per_second"],
                        m["items_s"],m["calls"],m["sequences"])
    header("新增诊断输入热时延，单位 ms","类型|原生 P50|原生 P95|三个读出共用一次编码 P50|共用 P95")
    for key,name in {"all":"全部",**names}.items():
        row(name,*[lang["timing"][m][key][p] for m in ("native","linear") for p in ("p50_ms","p95_ms")])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    with a.output.open("x") as stream:
        stream.write(render(a.root))
