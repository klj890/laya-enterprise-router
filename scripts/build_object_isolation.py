"""R26. Pre-enumerate every visible subset. Never send the map or the truth."""
import argparse
import json
from pathlib import Path
import random

from build_decision_diagnostics import OLD, check_old, question, YES
from compare_consumer_decisions import load
from replay_context_studies import EVIDENCE, ROOT, write
from run_consumer_decisions import sha, require

PRIOR = EVIDENCE/"decision-diagnostics-2026-12-12"
PLAN = ROOT/"docs/plans/2026-12-12-object-isolation.md"
LOCK = "68ec200e6a91fe7f15d37646f2bc3251ccc4acc3f3f279ea72b669de7174fef1"
PROMPT = "这段文字是否说明本次办理、使用或指代哪个对象，或明确说明还没选定？只有制度内容、历史规定、可用资料或答案，不算选择信息。"


def prior():
    check_old()
    require(sha(PRIOR/"manifest.json")==LOCK,"Previous manifest drift")
    for p,s in load(PRIOR/"manifest.json").items():
        require(sha(ROOT/p)==s, "Prior data or code changed: "+p)


def layout(state,task):
    msgs = json.loads(state)
    require(msgs[-1]["role"]=="user" and msgs[-1]["content"].endswith(task),"Task missing")
    before = msgs[-1]["content"][:-len(task)]
    require(not before or before.endswith("\n"),"Task boundary")
    msgs[-1]["content"]=before.rstrip("\n")
    lines=[(j,line) for j,m in enumerate(msgs) if m["role"]=="user" for line in m["content"].splitlines()]
    require(2<=len(lines)<=4 and all(text.strip() for _,text in lines),"Unexpected segmentation")
    return msgs,lines


def render(msgs,lines,mask,task):
    from laya.common import serialize_state
    keep=[]
    for j,m in enumerate(msgs):
        if m["role"]=="assistant":
            if keep and keep[-1]["role"]=="user":
                keep.append(m)
            continue
        parts=[s for i,(source,s) in enumerate(lines) if mask & (1<<i) and source==j]
        if j==len(msgs)-1:
            parts.append(task)
        if parts:
            keep.append(dict(role="user",content="\n".join(parts)))
    return serialize_state(keep)


def build(out):
    from laya.common import serialize_state
    from validate_context_sources import natural, archived
    prior()
    archived()
    families={"N-"+r[0]:r for r in natural.DEVELOPMENT}
    meta,inputs=load(OLD/"local-labels.json"),load(OLD/"inputs.json")
    previous=load(PRIOR/"requests.json")
    original={(v["arm"],v["row"],v["reverse"]):v["call"] for v in load(PRIOR/"local-map.json")}
    calls,seen,refs=[],{},[]
    def call(state,qs):
        key=json.dumps([state,qs],ensure_ascii=False)
        if key not in seen:
            seen[key]=len(calls)
            calls.append(dict(state=state,questions=qs))
        return seen[key]
    for m,d in zip(meta,inputs,strict=True):
        panel=m["panel"]
        if panel not in ("C_dev","N_dev","independent"):
            continue
        idx=m["index"]
        task=json.loads(previous[original["task",idx,False]]["state"])[0]["content"]
        msgs,lines=layout(d["state"],task)
        texts=[s for _,s in lines]
        subsets=[render(msgs,lines,i,task) for i in range(1<<len(lines))]
        require(subsets[-1]==d["state"] and subsets[0]==previous[original["task",idx,False]]["state"],"State drift")
        ref=dict(index=idx,segments=texts,orders=[])
        n=panel=="N_dev"
        if n:
            family=families[m["family"]]
            ref["oracle"]=sum(1<<i for i,s in enumerate(texts) if s in family[3])
            ref["names"]=sum(1<<i for i,s in enumerate(texts) if all(t in s for t in family[2]))
            require(ref["oracle"].bit_count()==int(m["variant"]!="unselected"),"Selection mismatch")
        for rev in (False,True):
            def schema(arm):
                source=idx if (arm,idx,rev) in original else 1422
                return previous[original[arm,source,rev]]["questions"]
            gates=[call(serialize_state([dict(role="user",content=s)]),question(PROMPT,YES,rev)) for s in texts]
            q=schema("object" if n else "bound")
            selector=[call(s,q) for s in subsets]
            proof=[call(d["state"],schema(k)) for k in (("rule_0","rule_1") if n else ("enough",))]
            ref["orders"].append(dict(gates=gates,selector=selector,proof=proof))
        refs.append(ref)
    require(len(refs)==432,"Support")
    order=list(range(len(calls)))
    random.Random(2601).shuffle(order)
    inv={old:i for i,old in enumerate(order)}
    for ref in refs:
        for r in ref["orders"]:
            for k in r:
                r[k]=[inv[i] for i in r[k]]
    require(len(calls)<5700,"Exceeds run budget")
    out.mkdir(exist_ok=False,parents=True)
    write(out/"requests26.json",[calls[j] for j in order])
    write(out/"local-map.json",refs)
    design=dict(calls=len(calls),rows=len(refs),source=LOCK,plan=sha(PLAN),builder=sha(__file__),
                requests=sha(out/"requests26.json"),mapping=sha(out/"local-map.json"))
    write(out/"design.json",design)
    print(design)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    build(parser.parse_args().out)
