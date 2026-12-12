"""Generate R19/R20 paper tables from the row ledgers, with no inference or fitting."""
import argparse
from pathlib import Path
from collections import Counter

from audit_context_record import check, read
from audit_long_studies import deltas, verify
from replay_context_studies import EVIDENCE, digest


def join(*numbers):
    return "、".join(map(str,numbers))


def counts(p):
    rows = p["predictions"]
    return Counter(x["gold_action"] for x in rows if x["gold_action"]==x["final_action"])


def triplet(p):
    v = counts(p)
    return join(v["retrieve"],v["skip"],v["clarify"])


def whole(p):
    return "{}（{}）".format(p["whole"]["correct"],join(*(p["request_completion"][str(n)]["correct"]
                                                     for n in (2,4,8))))


def table(title, headers, lines):
    data = [headers,["---"]*len(headers),*lines]
    check(all(len(row)==len(headers) for row in data),"Bad table width")
    return "\n\n## "+title+"\n\n"+"\n".join("|"+"|".join(map(str,row))+"|" for row in data)


def render():
    d,run = verify("record-alignment","")
    def get(name):
        return EVIDENCE/(name+"-2026-12-12.json")
    audit = read(get("record-alignment-audit"))
    cf = read(get("record-counterfactual"))
    new = read(get("independent-records"))
    check(new["original"]==audit["original"]==run["result_sha256"] and
          new["earlier"]==digest(get("record-counterfactual")) and
          cf["audit"]==digest(get("record-alignment-audit")) and
          digest(get("independent-records"))==digest(EVIDENCE/"independent-records-2026-12-12-repeat.json"),
          "Source drift")
    t, a, u = d["results"],audit["tables"],new["results"]
    for results in (t,u):
        for panels in results.values():
            for k,x in panels.items():
                check(sum(counts(x).values())==x["correct"],"Hits drift")
                if results is u:
                    check(x["vs_B"]==deltas(t["B"][k],x) and x["vs_E"]==deltas(t["E"][k],x),"Changes drift")
                    if not x["applicable"]:
                        check(x["predictions"]==t["B"][k]["predictions"],"Unexpected action change")
    text = "# 十九、二十轮逐组数据表\n\n由 [生成程序](../scripts/record_alignment_tables.py) 按原始记录导出。"+\
           "[实验说明与公式](record-alignment-2026-12-12.md)。数字均为计数，三类顺序为检索、跳过、澄清。"
    text += table("十九轮　短请求与训练侧留出",
        ["方案","短 /240","短三类各 /80","自由 /64","切换双对 /24","稳定双对 /8","历史折外 /108","家族全对 /42",
         "补充折外 /192","检索、直接、工具、澄清各 /48"],
        [[m,p["short"]["correct"],triplet(p["short"]),p["free"]["correct"],
          *(p["free"]["pairs"][key]["both_correct"] for key in ("switch","stable")),
          p["contexts"]["correct"],a[m]["contexts"]["families_all"],p["coverage"]["correct"],
          join(*(p["coverage"]["by_execution"][k]["correct"] for k in ("retrieve","direct","live_tool","clarify")))]
          for m,p in t.items()])
    text += table("十九轮　绑定四格与六条全对",
        ["方案","分区","总计 /384","三类各 /128","三问 /128","无备注四格 /32","有备注四格 /32",
         "有备注原词、改写各 /16","无、有备注六条各 /32"],
        [[m,label,p[k]["correct"],triplet(p[k]),p[k]["matched_histories"]["all_correct"],
          s["clean"]["square"],s["note"]["square"],join(s["note_literal"]["square"],s["note_alias"]["square"]),
          join(s["clean"]["six"],s["note"]["six"])]
         for m,p in t.items() for k,label in (("binding_train","折外"),("binding","验证"))
         for s in [a[m][k]["strata"]]])
    text += table("十九轮　长请求，括号内为 2、4、8 项",
        ["组","原长三类 /126、121、123","原长 /80（27、27、26）","独立 /72（各 24）","焦点 /72、无关 /264","直接长 /6（各 2）"],
        [[m,triplet(p["long"]),whole(p["long"]),whole(p["independent"]),
          join(p["independent"]["focus"]["correct"],p["independent"]["anchors"]["correct"]),whole(p["direct"])]
         for m,p in t.items()])
    text += table("十九轮　结构化条件",
        ["组","总计 /1920","三类 /512、768、640","仅甲、仅乙、近似、双方、缺值各 /384","原词、改写各 /960",
         "正序、反序各 /960","反序改判 /960","反序双对 /960"],
        [[m,p["structured"]["correct"],triplet(p["structured"]),
          join(*(s[k]["correct"] for k in ("a_only","b_only","near","both","missing"))),
          join(s["literal"]["correct"],s["alias"]["correct"]),join(s["forward"]["correct"],s["reverse"]["correct"]),
          a[m]["structured"]["order"]["changed"],a[m]["structured"]["order"]["both"]]
         for m,p in t.items() for s in [a[m]["structured"]["strata"]]])
    text += table("十九轮　E 相对各组的修复、损失",
        ["原组","原短","绑定折外","绑定验证","结构化","自由","历史折外","补充折外","原长整题","独立整题","直接整题"],
        [[name[0],*[join(len(v[k]["gained"]),len(v[k]["lost"])) for k in
                    ("short","binding_train","binding","structured","free","contexts","coverage")],
          *[join(len(v[k]["request_gains"]),len(v[k]["request_losses"])) for k in ("long","independent","direct")]]
          for name,v in audit["effects"].items()])
    text += table("两轮　F58 切换双对、保持双对、四格全对，每项分母 128",
        ["方案","乙改成无关","乙改成近似","乙改为缺值"],
        [[m,*[join(*(s[key][metric] for metric in ("switch","stay","joint"))) for key in ("a_only","near","missing")]]
         for m,s in [*((m,x["summary"]) for m,x in cf["results"].items()),
                     *((m,x["structured"]["contrast"]["summary"]) for m,x in u.items())]])
    text += table("二十轮　F61 训练分界、正类答对、负类答对",
        ["留出绑定领域","正、负分母","lex","sem","mix"],
        [[d["support"]["domains"][int(k)] if k!="None" else "全量拟合",join(h["lex"]["positive"],h["lex"]["negative"]),
          *[join(round(h[m]["cut"],6),h[m]["tp"],h[m]["tn"]) for m in ("lex","sem","mix")]]
         for k,h in new["heads"].items()])
    text += table("二十轮　独立判断",
        ["方案","绑定折外 /384","绑定验证 /384","绑定三类各 /128","结构化 /1920","结构化三类 /512、768、640",
         "双方双对 /128","结构化相对 rank 修复、损失","反序改判 /960"],
        [[m,p["binding_train"]["correct"],p["binding"]["correct"],triplet(p["binding"]),
          s["correct"],triplet(s),new["criteria"][m]["both"],
          join(len(s["vs_rank"]["gained"]),len(s["vs_rank"]["lost"])) if m!="rank" else "—",s["order_changes"]]
         for m,p in u.items() for s in [p["structured"]]])
    text += table("二十轮　F62 同一历史下两问双对，每项为实际、可行上限、并列、逆序，各 /128",
        ["方案","仅甲","仅乙","相近字段","缺值"],
        [[m,*[join(*(f[k][j] for j in ("actual","feasible","tied","reversed"))) for k in ("a_only","b_only","near","missing")]]
         for m,p in u.items() for f in [p["structured"]["feasibility"]]])
    return text+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    text = render()
    with args.output.open("x") as stream:
        stream.write(text)
