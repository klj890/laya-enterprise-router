"""Recount R21/R22 tables from immutable development scores and masks."""
import argparse
from math import fsum
from pathlib import Path

from audit_context_record import check, read
from audit_three_way_reopening import decide
from replay_context_studies import EVIDENCE, digest


def replay(meta, margins, rule):
    # Direct pair comparison, independent of the grouping routine in R22.
    output = []
    for m,x in zip(meta,margins,strict=True):
        if not m["present"]:
            output.append(False)
            continue
        peers = [y for n,y in zip(meta,margins,strict=True)
                 if n["present"] and n["request"]==m["request"] and n["history"]==m["history"]]
        top = all(y<=x for y in peers)
        above = x>fsum(peers)/len(peers)
        take = dict(point=x>=0,top=top,capped=top and x>=0,
                    relative=above,conservative=above and x>=0)
        output.append(take["point" if len(peers)==1 else rule])
    return output


def render():
    src = EVIDENCE/"context-residual-2026-12-12/results.json"
    old = EVIDENCE/"evidence-gate-2026-12-12/results.json"
    study,audit = read(src),read(EVIDENCE/"context-residual-audit-2026-12-12.json")
    report = read(EVIDENCE/"sibling-relevance-2026-12-12.json")
    check(report==read(EVIDENCE/"sibling-relevance-2026-12-12-repeat.json"),"Repeat drift")
    check([digest(src),digest(old)]==report["inputs"],"Input drift")
    gate = read(old)["results"]
    lines = ["# 第 21、22 轮逐项复算表","",
             "[研究报告](context-residual-2026-12-12.md) · [制表程序](../scripts/context_residual_tables.py)","","以下均为合成开发数据。分子为计数。逐项、整题、家族和材料的分母分别标注。",""]

    def table(title,columns,rows):
        keys = columns.split()
        lines.extend(["## "+title,"","|"+"|".join(keys)+"|","|"+"---|"*len(keys)])
        for row in rows:
            check(len(row)==len(keys),"Column count")
            lines.append("|"+"|".join(map(str,row))+"|")
        lines.append("")

    def rates(vals):
        return "、".join(f"{v['correct']}/{v['total']}" for v in vals.values())

    train,free,topics,short,long,limits = [],[],[],[],[],[]
    masks = study["metadata"]
    for arm,p in study["results"].items():
        z = audit["tables"][arm]
        for k in ("fold","source"):
            sub = z[k]["routed"]
            delta = z[k]["vs_H"]
            train.append([arm,k,sub["items"]["correct"],sub["all_correct"],
                          *[sub["topics"][s][x] for s in ("pair","triplet") for x in ("correct","all_correct")],
                          len(delta["gained"]),len(delta["lost"])])
        for k in ("raw","routed"):
            sub = z["free"][k]
            sw,stable = (sub["pairs"][j] for j in ("switch","stable"))
            free.append([arm,k,sub["items"]["correct"],sw["changed"],sw["both_correct"],
                         stable["changed"],stable["both_correct"]])
        for topic,row in z["free"]["routed"]["topics"].items():
            ids = {m["id"] for m in masks["free"] if m["domain"]==topic}
            topics.append([arm,topic,row["total"],row["correct"],row["groups"],row["all_correct"],
                           *[len(ids.intersection(z["free"]["vs_H"][x])) for x in ("gained","lost")]])
        matrix = z["short"]["counts"]["matrix_gold_by_prediction"]
        short.append([arm,p["short"]["correct"],*[matrix[j][j] for j in study["labels"]],
                      p["binding"]["correct"],z["binding"]["routed"]["all_correct"]])
        for k in ("long","independent","direct"):
            q = p[k]
            delta = z[k]["vs_H"]
            long.append([arm,k,f"{q['correct']}/{q['total']}",rates(q["request_completion"]),
                         f"{q['whole']['correct']}/{q['whole']['total']}",
                         q.get("focus",{}).get("correct","—"),q.get("focus",{}).get("all_three_correct","—"),
                         len(z[k]["damage"]) if k=="independent" else "—",
                         len(delta["request_gains"]),len(delta["request_losses"])])
    for k,v in audit["upper"].items():
        limits.append([k,len(masks[k]),sum(m["present"] for m in masks[k]),v["selected"],
                       len(v["locked_errors"]),v["max_items"],v["max_requests"],rates(v["buckets"])])
    table("1　四折与互换来源，增失相对同设置 H","表示 留出 条/108 家族/42 对条/36 对全/18 三元条/72 三元全/24 增条 失条",train)
    table("2　自由对话，raw 全用历史，routed 使用固定筛选","表示 设置 条/64 切换变/24 切换双对/24 稳定变/8 稳定双对/8",free)
    table("3　筛选后按主题，增失相对 H","表示 主题 总条 对条 总组 双对 增条 失条",topics)
    table("4　短验证按真值类别及绑定","表示 短/240 检索/80 跳过/80 澄清/80 绑定/384 绑定全组/128",short)
    table("5　多任务，增失相对 H，仅独立长有焦点和无关项标记","表示 集合 条 2、4、8项整题 整题 焦点/72 焦点全/24 误伤/264 增题 失题",long)
    table("6　固定筛选下的理想上界 F65，单项请求只列一档","集合 总条 有历史 用历史 锁死错误 条上界 整题上界 各档整题上界",limits)
    all_panels,challenge,independent = [],[],[]
    for arm,panels in report["results"].items():
        signal,rule = arm.split("/")
        for k,p in panels.items():
            scores = gate[signal][k]["gate_margins"]
            flags = replay(masks[k],scores,rule)
            check(flags==p["use_mask"],"Mask drift")
            raw = [decide(s) for s in study["results"]["H"][k]["scores"]]
            base = [r["final_action"] for r in gate["body"][k]["predictions"]]
            expected = [h if f else q for h,f,q in zip(raw,flags,base,strict=True)]
            check(expected==[r["final_action"] for r in p["predictions"]],"Action drift")
            if k=="independent":
                ids = [i for i,m in enumerate(masks[k]) if not m["is_focus"]]
                removed = replay([masks[k][i] for i in ids],[scores[i] for i in ids],rule)
                check(removed==p["removed"]["use_mask"],"Removal drift")
                check([raw[i] if f else base[i] for i,f in zip(ids,removed,strict=True)]==
                      p["removed"]["actions"],"Removal action drift")
        all_panels.append([arm,*[panels[k]["correct"] for k in ("short","binding","free","long","independent","direct")],
                           *[panels[k]["whole"]["correct"] for k in ("long","independent","direct")]])
        p = panels["independent"]
        f,h = (p[x]["counts"] for x in ("full","removed"))
        independent.append([arm,rates(p["request_completion"]),f["whole"],f["focus_used"],f["focus_hits"],
                            p["focus"]["all_three_correct"],f.get("anchor_used",0),f.get("anchor_damage",0),
                            len(p["vs_point"]["request_gains"]),len(p["vs_point"]["request_losses"]),
                            h.get("anchor_used",0),h.get("anchor_damage",0),h["whole"]])
        v = report["probes"][arm]["counts"]
        challenge.append([arm,*[v[x] for x in ("ties","shared_kept","shared_both","irrelevant_rejected",
                                                "irrelevant_both_rejected","exact_tasks","exact_requests")]])
    table("7　四种信号与五种规则，六个面板","信号/规则 短/240 绑定/384 自由/64 原长/370 独立/336 直接/28 原整/80 独整/72 直整/6",all_panels)
    table("8　独立长，增失相对各自 point，末三列为移除焦点后的同组诊断","信号/规则 2、4、8项整题 整/72 焦用/72 焦对/72 全/24 无关用/264 误伤/264 增题 失题 删后用/264 删后伤/264 删后整/72",independent)
    table("9　多段材料，材料集合完全匹配与否单独计数","信号/规则 共享同分/8 共享保留/16 共享双留/8 无关拒/16 无关双拒/8 任务全/16 请求全/8",challenge)
    return "\n".join(lines)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    result = render()
    with parser.parse_args().output.open("x") as f:
        f.write(result)
