"""R25 local preparation. Only requests.json leaves this machine."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from consumer_panel import SIZES
from replay_context_studies import ROOT, EVIDENCE, write
from run_consumer_decisions import sha, require

OLD = EVIDENCE/"consumer-decisions-2026-12-12"
PLAN = ROOT/"docs/plans/2026-12-12-decision-diagnostics.md"
MANIFEST = "9b26553bdb83da9126c7cc90c35afba269d9899426639398f0c9790f1b056e15"
HAN = re.compile(r"[\u3400-\u9fff]")
YES = {"yes":"是", "no":"否"}
B = "结合上下文，本次任务所指对象是否已唯一确定？有多个候选但没有选中任何一个时回答否。无需判断能否回答任务。"
S = "针对本次任务实际选中的对象，现有材料是否已给出足够、仍然有效的答案，无需另查内部资料？其他对象的材料和废止规定不算。"
VALID = "这条材料给出的规则现在是否可以作为现行规定执行？已撤销、失效或仅留档的规则回答否。"


def check_old():
    require(sha(OLD/"manifest.json")==MANIFEST, "R24 manifest drift")
    manifest = json.loads((OLD/"manifest.json").read_text())
    for name in ("inputs.json","local-labels.json","flash-l4/predictions.jsonl","flash-l4/run.json"):
        require(sha(OLD/name)==manifest[str((OLD/name).relative_to(ROOT))], name)


def question(prompt, options, reverse):
    return {"probe":dict(type="choice",instructions=prompt,
                         criteria=dict(list(options.items())[::(-1 if reverse else 1)]))}


def views(text):
    return dict(task=text, han="".join(HAN.findall(text)), shape=HAN.sub("□",text))


def build(out):
    from validate_context_sources import base, natural
    from laya.common import serialize_state
    check_old()
    data = base.load()[0]
    schema = json.loads((ROOT/"schema.json").read_text())
    require(sha(ROOT/"schema.json")==json.loads((OLD/"flash-l4/run.json").read_text())["schema"], "Schema")
    meta = json.loads((OLD/"local-labels.json").read_text())
    inputs = json.loads((OLD/"inputs.json").read_text())
    nrows = {"N-"+v["family"]+"-"+v["variant"]:v for v in natural.panel(natural.DEVELOPMENT)}
    calls, refs, seen = [], [], {}
    def add(state, questions, arm, gold, idx, family, reverse=False):
        k = json.dumps([state,questions], ensure_ascii=False)
        if arm=="full" or k not in seen:
            pos = len(calls)
            calls.append(dict(state=state, questions=questions))
            if arm!="full":
                seen[k] = pos
        else:
            pos = seen[k]
        refs.append(dict(row=idx,family=family,arm=arm,reverse=reverse,gold=gold,call=pos))

    def message(text):
        require(bool(text.strip()), "Empty view")
        return serialize_state([dict(role="user",content=text)])

    def probe(arm, text, opts, gold, state, idx, fam):
        for rev in (False,True):
            add(state, question(text,opts,rev), arm, gold, idx, fam, rev)

    for i,(d,m) in enumerate(zip(inputs,meta,strict=True)):
        require(d["index"]==m["index"]==i,"Order")
        add(d["state"],schema,"full",m["gold"],i,m["family"])
    count = Counter()
    for i,(d,m) in enumerate(zip(inputs,meta,strict=True)):
        panel, fam, gold, state = m["panel"],m["family"],m["gold"],d["state"]
        task = json.loads(state)[-1]["content"]
        if panel in ("long","independent","direct"):
            row = data[panel][count[panel]]
            require(row["id"]==m["id"] and serialize_state(row["state"])==state,"Projection drift")
            task = row["projection_components"]["task"]
        count[panel]+=1
        for arm, text in views(task).items():
            if arm=="task" or panel in ("short","long"):
                add(message(text),schema,arm,gold,i,fam)
        if panel in ("C_dev","N_dev") or (panel=="independent" and m["is_focus"]):
            probe("bound",B,YES,"no" if gold=="clarify" else "yes",state,i,fam)
            probe("enough",S,YES,{"skip":"yes","retrieve":"no","clarify":None}[gold],state,i,fam)
        if panel=="N_dev":
            a = nrows[m["id"]]
            require(a["label"]==gold and json.loads(state)[0]["content"]==a["evidence"],"N evidence drift")
            opts = dict(zip(("a","b"),a["options"],strict=True),unknown="尚未选定对象")
            probe("object","根据材料，本次任务实际选中了哪一个对象？忽略有无对应规则。",opts,
                  {0:"a",1:"b",None:"unknown"}[a["current"]],state,i,fam)
            for j, obj in enumerate(a["options"]):
                prompt = f"不管用户本次选中谁，材料中是否给出了适用于「{obj}」且仍有效的所问规则？只有旧版或其他对象的规定时回答否。"
                probe("rule_"+str(j),prompt,YES,"yes" if j in a["valid"] else "no",state,i,fam)
    require(count==SIZES, "Panel support")
    for family,_,_,_,rules,withdrawn in natural.DEVELOPMENT:
        for j,sentence in enumerate([*rules,withdrawn]):
            require(any(m["family"]=="N-"+family and sentence in d["state"]
                        for m,d in zip(meta,inputs,strict=True)), "Non-archived text")
            probe("valid",VALID,YES,"yes" if j<2 else "no",message(sentence),family+str(j),"N-"+family)
    order = list(range(len(inputs),len(calls)))
    random.Random(20261212).shuffle(order)
    order = list(range(len(inputs)))+order
    inv = {idx:i for i,idx in enumerate(order)}
    for r in refs:
        r["call"] = inv[r["call"]]
    out.mkdir(exist_ok=False,parents=True)
    write(out/"requests.json",[calls[j] for j in order])
    write(out/"local-map.json",refs)
    record = dict(plan=sha(PLAN),source=MANIFEST,builder=sha(__file__),calls=len(calls),
                  requests=sha(out/"requests.json"),mapping=sha(out/"local-map.json"),
                  counts=Counter(r["arm"] for r in refs))
    write(out/"design.json",record)
    print(record)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    build(parser.parse_args().out)
