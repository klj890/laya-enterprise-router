"""Render R30 evidence and append comparable rows to the MPS ledger."""
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1]/"reports"
SOURCES = {28:"factor-readouts",29:"weight-language",30:"semantic-recovery"}


def read(n,key="results"):
    return json.loads((REPORTS/"evidence"/(SOURCES[n]+"-2026-12-12")/(key+".json")).read_text())


def table(title,header,rows):
    lines = ["## "+title,"","|"+header+"|","|"+"---|"*(1+header.count("|"))]
    for row in rows:
        if len(row)!=1+header.count("|"):
            raise ValueError(title)
        lines.append("|"+"|".join(f"{v:.2f}" if isinstance(v,float) else str(v) for v in row)+"|")
    return "\n".join(lines)+"\n"


def ledger():
    rows = []
    for n,methods in [(28,dict(native="native",r27="Q_H",r28="P_BS",center="Center_Joint")),
                      (29,dict(serial="W",eager="W",lazy="W")),(30,dict(W="W",DR="DR",DL="DL"))]:
        data = read(n)
        panels = data.get("quality",data)["panels"]
        for arm,key in methods.items():
            def metric(k,v):
                return panels[k]["metrics"][key][v]
            times = data["timing"][arm]
            hot = [r["requests" if n==28 else "hot"] for r in times]
            if [r["n"] for r in hot]!=[72,72] or times[0]["items"]["n"]!=336:
                raise ValueError("Support changed")
            rows.append([n,arm,key,metric("short","correct"),metric("free","correct"),metric("long","passed"),
                         metric("independent","passed"),times[0]["items"]["p95_ms"],
                         *[h["p95_ms"] for h in hot],*[h["per_second"] for h in hot]])
    return table("同机比较，M3 Pro MPS FP32，时间为毫秒",
        "计时轮|进程|判决|短 /240|自由 /64|原长 /80|独立长 /72|单项 P95|整题 P95 ①|整题 P95 ②|题/s ①|题/s ②",rows)


def render():
    j = read(30)
    p = j["panels"]
    l = p["language"]
    arms = list(l["binary"])
    train = read(30,"fit")["training"]
    lines = ["# 第 30 轮　完整对照和跨轮同机记录\n",
             "[分析](semantic-recovery-2026-12-12.md) · [复算](semantic-recovery-procedure-2026-12-12.md) · [逐项证据](evidence/semantic-recovery-2026-12-12/results.json)\n",
             "W 是上轮加权基线。A 为 v2，B 为 v3 子集，C 为完整 v3，D 为 v2 加旧历史。R 表示岭回归，L 表示逻辑回归。native 为原生 run-3。\n"]
    rows = []
    for a in arms:
        r = train[a[0]]
        f = r["fit"][a[1]]
        rows.append([a,len(r["ids"]),r["families"],r["history"],r["labels"]["clarify"],f["correct"],
                     1000*f["seconds"],f.get("steps","—")])
    lines.append(table("二分类拟合，编码耗时另列","配置|训练行|家族|含历史|需澄清|训练正确|拟合 ms|Newton 步",rows))
    rows = []
    for a,m in l["metrics"].items():
        v = l["language"][a]
        rows.append([a,*v["by_kind"].values(),m["correct"],m["clarify_missed"],m["clarify_extra"],v["paired"],m["complete"]])
    lines.append(table("三路动作，各表达条件 12 条","配置|原句|错字|乱序|混合|混合错拼|缺参|混合缺参|严重破损|恢复|总对 /108|漏问 /36|误问 /72|成对 /12|全族 /12",rows))
    lines.append(table("语言二分类，保义含原句，KL 仅对逻辑头计算",
        "配置|仅末句 /108|含历史 /108|保义放行 /60|恢复放行 /12|跨界 /12|KL",
        [[a,l["binary"][a]["q_correct"],l["binary"][a]["correct"],v["readable"],v["restored"],
          v["binary_pair"],f'{v["kl"]:.5f}' if "kl" in v else "—"] for a,v in l["language"].items() if a in arms]))
    lines.append(table("各面板二分类，单元格依次为正确、漏问、误问",
        "面板|行|应问|"+"|".join(arms),[[k,len(d["ids"]),d["binary"]["AL"]["negative"],
        *[" / ".join(str(d["binary"][a][i]) for i in ("correct","missed","extra")) for a in arms]] for k,d in p.items()]))
    rows = []
    for k,d in p.items():
        if k=="language":
            continue
        for a,v in d.get("metrics",{}).items():
            rows.append([k,a,f'{v["correct"]}/{v["n"]}',f'{v["passed"]}/{v["requests"]}',
                         f'{v["complete"]}/{v["families"]}',v["errors"].get("retrieve_skip",0),
                         v["clarify_missed"],v["clarify_extra"]])
    lines.append(table("旧面板三路动作","面板|配置|正确项|整题|全族|应查却跳过|漏问|误问",rows))
    rows = []
    for a,v in p["independent"]["paired"].items():
        rows.append([a,len(v["gained"]),len(v["lost"]),len(v["item_gained"]),len(v["item_lost"]),
                     v["delta"]*100,*[b*100 for b in v["interval"]]])
    lines.append(table("独立长相对 W，整题率差和探索性重采样范围按百分点计，24 族未达正式区间门槛",
                       "配置|新对题|新错题|新对项|新错项|率差|下界|上界",rows))
    rows = []
    for a in arms:
        for mode,v in j["followup"]["independent"][a].items():
            m = j["followup"]["language"][a][mode]
            rows.append([a,mode,v["correct"],v["passed"],v["focus"]["losses"],v["anchors"]["losses"],
                         m["correct"],m["paired"]])
    lines.append(table("事后历史消融，Q 仅末句，G 按旧分流，full 有历史就使用",
        "配置|输入|独立长项 /336|整题 /72|焦点新错|固定项新错|语言 /108|恢复对 /12",rows))
    rows = []
    for a,v in j["timing"].items():
        for i,t in enumerate(v,1):
            h = t["hot"]
            rows.append([a,i,t["start"][11:19],t["load"],t["first_ms"],h["p50_ms"],h["p95_ms"],h["p99_ms"],
                        h["per_second"],*[(t["items"] or {}).get(k,"—") for k in ("p50_ms","p95_ms","per_second")],
                        t["driver"]/2**30,t["rss"]/2**30])
    lines.append(table("本轮计时，加载为秒，推理时间为毫秒，内存为 GiB",
        "配置|遍|UTC|加载|首题|整题 P50|P95|P99|题/s|单项 P50|P95|项/s|驱动采样最大|峰值 RSS",rows))
    lines.extend([ledger(),"跨轮按独立长的 72 道题和 336 个子项对齐。各轮独立启动，第一遍另测单项，短、自由和原长只列质量。驱动分配和 RSS 有重叠。原生和各研究分支前处理不同，计时不含拆题及业务执行。"])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    with (REPORTS/"semantic-recovery-tables-2026-12-12.md").open("x") as f:
        f.write(render())
