"""Reconstruct the R23 experiment from score archives, without weights."""
import argparse
from collections import defaultdict
from pathlib import Path

import validate_context_sources as study
from audit_context_record import check, recount
from audit_context_residual import summarize
from audit_long_studies import deltas, verify
from audit_three_way_reopening import LABELS, decide
from replay_context_studies import compare, digest, write


def contribution(o,oc,on,ocn):
    c = (oc-o+ocn-on)/2
    n = (on-o+ocn-oc)/2
    check(c+n==ocn-o,"Source decomposition")
    return dict(C=c,N=n,interaction=ocn-oc-on+o,net=ocn-o)


def crossed(meta, actions, panel):
    required = ({"00":"clarify","01":"clarify","10":"retrieve","11":"skip"} if panel=="C_dev" else
                {"first_rule_first":"skip","first_rule_second":"retrieve",
                 "second_rule_first":"retrieve","second_rule_second":"skip"})
    groups = defaultdict(dict)
    for row,action in zip(meta,actions,strict=True):
        key = row["variant"]
        cells = groups[row["scenario_family_id"]]
        check(key not in cells,"Duplicate cell")
        if key in required:
            check(required[key]==row["label"],"Cell label changed")
        cells[key] = row["label"]==action
    check(all(required.keys()<=cells.keys() for cells in groups.values()),"Incomplete grid")
    return {name:dict(grid=all(cells[k] for k in required),whole=all(cells.values()),cells=cells)
            for name,cells in groups.items()}


def audit():
    r,log = verify(study.NAME,"")
    second,rep = verify(study.NAME,"-repeat")
    count = compare(r,second)
    old,prior = verify("context-residual","")
    gate,glog = verify("evidence-gate","")
    check(r["r21"]==prior["result_sha256"]==study.R21 and r["labels"]==LABELS and
          glog["result_sha256"]==old["sources"]["evidence-gate"],"Reference mismatch")
    check(count==14*(1422+96) and not any(r["overlap"].values()),"Wrong support")
    extra,pairs = study.archived()
    check(r["extra"]==extra and r["inputs"]=={**old["inputs"],
          **{k:study.base.panel_hash(v) for k,v in pairs.items()}},"Historical data drift")
    metrics,details = {},{}
    for arm,panels in r["results"].items():
        view,source = arm.split("/")
        m,info = {},{}
        for k,p in panels.items():
            rows = p["predictions"]
            raw = [decide(s) for s in p["scores"]]
            final = [a["final_action"] for a in rows]
            counts = recount(p)
            check(counts["correct"]==p["correct"],"Item drift")
            m[k] = p["correct"]
            info[k] = dict(counts=counts,changes=deltas(r["results"][view+"/O"][k],p))
            if k in extra:
                check([(row["id"],row["label"]) for row in extra[k]]==
                      [(row["id"],row["gold_action"]) for row in rows] and raw==final,"Historical action drift")
                grid = crossed(extra[k],final,k)
                check(len(grid)==8,"Family count drift")
                info[k]["families"] = grid
                for field in ("grid","whole"):
                    m[k+"_"+field] = sum(x[field] for x in grid.values())
                continue
            if source=="O":
                check(p==old["results"][view][k],"O drift")
            body = gate["results"]["body"][k]["predictions"]
            flags = gate["results"]["both"][k]["use_mask"]
            check(final==[v if f else b["final_action"] for v,f,b in zip(raw,flags,body,strict=True)],"Gate drift")
            meta = old["metadata"][k]
            stats = summarize(rows,meta,final)
            if k=="free":
                for name in ("stable","switch"):
                    m[name] = stats["pairs"][name]["both_correct"]
                info[k]["raw"] = summarize(rows,meta,raw)
                info[k]["routed"] = stats
            if "whole" in p:
                bins = counts["whole_requests"]
                m[k+"_whole"] = sum(q["correct"] for q in bins.values())
                check(m[k+"_whole"]==p["whole"]["correct"],"Whole count drift")
                if k=="independent":
                    for n in (2,4,8):
                        m[f"size{n}"] = bins[str(n)]["correct"]
                    damage = [v["id"] for v,b,a in zip(meta,body,final,strict=True)
                              if not v["is_focus"] and b["final_action"]==v["gold"]!=a]
                    info[k]["damage"] = damage
                    m["damage"] = len(damage)
                    focus = defaultdict(list)
                    for v,a in zip(meta,final,strict=True):
                        if v["is_focus"]:
                            focus[v["family"]].append(v["gold"]==a)
                    check(len(focus)==24 and all(len(h)==3 for h in focus.values()),"Focus support")
                    m["focus"] = sum(map(sum,focus.values()))
                    m["triplets"] = sum(map(all,focus.values()))
                    check(m["triplets"]==p["focus"]["all_three_correct"],"Focus drift")
        metrics[arm],details[arm] = m,info
    o,new = metrics["H/O"],metrics["H/OCN"]
    passed = {k:new[k]>o[k] for k in ("C_dev_grid","N_dev_grid","switch")}
    passed.update(stable=new["stable"]>=o["stable"],whole=new["independent_whole"]>=o["independent_whole"],
                  damage=new["damage"]<=o["damage"])
    effects = {arm:{k:contribution(*(metrics[arm+"/"+s][k] for s in ("O","OC","ON","OCN")))
                    for k in o} for arm in ("H","J")}
    return dict(code=digest(Path(__file__)),original=log["result_sha256"],repeat=rep["result_sha256"],
                records=count,metrics=metrics,details=details,effects=effects,criteria=passed,main=all(passed.values()))


def tables(a):
    lines = ["# 第 23 轮来源迁移复算表","","[实验报告](context-sources-2026-12-12.md) · [逐项得失和计数](evidence/context-sources-audit-2026-12-12.json)","",
             "H 表示仅历史，J 表示有序问题与历史。O 为既有对话，C 为绑定与材料交叉，N 为有效和撤回规则。所有面板均为合成开发材料。",""]
    for title,headers,keys in [
        ("已有交叉开发家族与自由对话","C条/32 C四格/8 N条/64 N四格/8 N八格/8 自由/64 切换双对/24 稳定双对/8",
         "C_dev C_dev_grid N_dev N_dev_grid N_dev_whole free switch stable"),
        ("独立长，误伤以仅正文动作正确为前提","条/336 2项/24 4项/24 8项/24 整题/72 焦点/72 焦点全/24 误伤/264",
         "independent size2 size4 size8 independent_whole focus triplets damage"),
        ("其他面板，原长筛选固定为空","短/240 绑定/384 原长/370 原长整/80 直接/28 直接整/6",
         "short binding long long_whole direct direct_whole")]:
        lines.extend(["## "+title,"","|表示/拟合|"+"|".join(headers.split())+"|","|"+"---|"*(1+len(keys.split()))])
        for arm,m in a["metrics"].items():
            lines.append("|"+arm+"|"+"|".join(str(m[k]) for k in keys.split())+"|")
        lines.append("")
    lines.extend(["## F68 边际分解，单位同上。误伤列正值表示恶化","","|表示|计数|C 贡献|N 贡献|交互|净变化|","|---|---|---|---|---|---|"])
    for arm,rows in a["effects"].items():
        for key,m in rows.items():
            lines.append(f"|{arm}|{key}|{m['C']}|{m['N']}|{m['interaction']}|{m['net']}|")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--tables",type=Path,required=True)
    args = parser.parse_args()
    report = audit()
    text = tables(report)
    write(args.output,report)
    with args.tables.open("x") as f:
        f.write(text)
    print(report["records"],report["criteria"],report["main"])
