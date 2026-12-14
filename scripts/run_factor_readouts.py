"""R28 train-only fitting, six complete template folds and full development inference."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from time import perf_counter

import torch
from factor_readouts import *
from run_context_applicability import training, material, load_agent, panel_hash, write, EVAL
from validate_context_sources import archived, isolation, natural, crossed
from validate_template_transfer import fold_index, view


def factors(split):
    c=crossed.panel(crossed.TRAIN if split=="train" else crossed.DEVELOPMENT)
    fam=natural.TRAIN if split=="train" else natural.DEVELOPMENT
    cases=natural.panel(fam)
    b=[r.bound for r in c]+[r["current"] is not None for r in cases]
    s=[r.sufficient for r in c]+[None if r["current"] is None else r["current"] in r["valid"] for r in cases]
    rules=[(name,text,i<2) for name,_,_,_,valid,old in fam for i,text in enumerate((*valid,old))]
    return b,s,rules


def prepare():
    data,old,pairs,impact=material()
    inputs,body,ctx,labels=training(data,old,pairs,impact)
    extra,more=archived()
    origin=[(r["state"][-1]["content"],r["state"][0]["content"]) for r in ctx]
    isolation(dict(train=origin,**more))
    pairs.update(more)
    pairs["origin"]=origin
    data.update(extra)
    templates={r["id"]:r["scenario_family_id"] for r in data["coverage"]}
    for line in (ROOT/"data-v3-long/train.jsonl").read_text().splitlines():
        row=__import__("json").loads(line)
        require(row["split"]=="train","Only training templates")
        for part in row["subtasks"]:
            templates[row["id"]+":"+part["subtask_id"]]=part["task_template_family"]
    require(set(templates)=={r["id"] for r in body},"Body coverage")
    ref=load(R27/"local.json")
    for k,v in inputs.items():
        require(panel_hash(v)==ref["fit_inputs"][k]["sha256"],"Changed training input")
    for k in EVAL:
        require(panel_hash(pairs[k])==ref["pairs"][k],"Changed development input")
    return data,pairs,inputs,body,ctx,labels,templates


def variable_heads(agent,data,pairs,ctx,heads):
    rows=data["C_train"]+data["N_train"]
    require(all(r["split"]=="train" for r in rows),"Invalid factor source")
    x=embed(agent,[states(h,q) for q,h in pairs["C_train"]+pairs["N_train"]])
    b,s,rules=factors("train")
    defined=np.array([v is not None for v in s])
    require(len(b)==len(x)==len(s),"Factor length")
    require(all(r["label"]==("clarify" if not i else "skip" if j else "retrieve")
                for r,i,j in zip(rows,b,s,strict=True)),"Factor alignment")
    heads.update(B=linear(x,labels=b),S=linear(x[defined],labels=[v for v in s if v is not None]),
                 CN=linear(x,rows),Joint=linear(embed(agent,[states(h,q) for q,h in pairs["origin"]]),ctx))
    vr=embed(agent,[states(text) for _,text,_ in rules])
    heads["V"]=linear(vr,labels=[v for _,_,v in rules])
    return dict(n=len(b),bound=sum(b),sufficient=sum(v is True for v in s),
                eligible=int(defined.sum()),rules=len(rules),hash=panel_hash([b,s,rules]))


def folds(data,body,x,raw,templates):
    slots=fold_index(data["coverage"])+[-1]*len(data["long_train"])
    records=[]
    for fold in range(6):
        train=[i for i,k in enumerate(slots) if k!=fold]
        held=[i for i,k in enumerate(slots) if k==fold]
        def groups(ids):
            return {templates[body[i]["id"]] for i in ids}
        require(not groups(train)&groups(held) and len(held)==32,"Template leakage")
        model=body_heads(x[train],raw[train],[body[i] for i in train],templates)
        out=pack(predict_body(model,x[held],raw[held]))
        records.extend(dict(id=body[i]["id"],family=body[i]["scenario_family_id"],fold=fold,
                            gold=body[i]["label"],scores=r) for i,r in zip(held,out,strict=True))
    return records


def run(temp,output):
    check()
    torch.set_num_threads(2)
    times={}
    def timed(k,f,*args):
        start=perf_counter()
        result=f(*args)
        times[k]=perf_counter()-start
        return result
    data,pairs,inputs,body,ctx,labels,templates=timed("prepare",prepare)
    agent=timed("load",load_agent,MODEL,"mps")
    require(next(agent.model.encoder.parameters()).dtype==torch.float32,"Precision drift")
    timed("cold_encoder",embed,agent,inputs["Q"][:1])
    print("Encoding existing training inputs",flush=True)
    x=timed("clean",embed,agent,inputs["Q"])
    raw=timed("raw",embed,agent,[states(view(r,"raw")[0]) for r in body])
    cross=timed("folds",folds,data,body,x,raw,templates)
    heads=timed("body",body_heads,x,raw,body,templates)
    def baseline():
        return dict(H=linear(embed(agent,inputs["H"]),ctx),
                    T=linear(embed(agent,inputs["T"]),labels=labels[:len(inputs["T"])]),
                    J=linear(embed(agent,inputs["J"]),labels=labels))
    heads.update(timed("baseline",baseline))
    fit=timed("factor",variable_heads,agent,data,pairs,ctx,heads)
    artifacts={}
    for key,names in (("r27",("Q","H","T","J")),("r28",("missing","retrieve","B","S","T","J"))):
        target=temp/(key+".json")
        write(target,{k:[a.tolist() for a in heads[k]] for k in names})
        artifacts[key]=dict(sha=sha(target),values=sum(a.size for k in names for a in heads[k]))
    write(temp/"pairs.json",[dict(id=r["id"],q=q,h=h) for r,(q,h) in
                             zip(data["independent"],pairs["independent"],strict=True)])
    print("Fitted",fit,"benchmark ready",flush=True)
    panels={}
    def evaluate(key):
        examples=pairs[key]
        q=embed(agent,[states(a) for a,b in examples])
        j=embed(agent,[states(b,a) for a,b in examples])
        h=embed(agent,[states(b) for a,b in examples])
        unclean=[view(r,"raw")[0] for r in data[key]] if key in EVAL else [a for a,b in examples]
        raw=embed(agent,[states(a) for a in unclean])
        rows=score(heads,q,j,h,raw)
        for s,r,(a,b),u in zip(rows,data[key],examples,unclean,strict=True):
            s.update(id=r["id"],present=bool(b),raw_changed=u!=a)
        return rows
    for key in (*EVAL,"C_dev","N_dev"):
        panels[key]=timed(key,evaluate,key)
        print(key,len(panels[key]),flush=True)
    rules=factors("dev")[2]
    value=apply(heads,embed(agent,[states(text) for _,text,_ in rules]),"V")
    write(output,dict(plan=sha(PLAN),code=sha(__file__),common=sha(Path(__file__).with_name("factor_readouts.py")),
                      source=LOCK,torch=torch.__version__,device=str(agent.device),dtype="float32",
                      done=datetime.now(timezone.utc).isoformat(),times=times,templates=len(set(templates.values())),
                      train=fit,artifacts=artifacts,folds=cross,rules=value.tolist(),scores=panels))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("temp",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    require(not a.output.exists(),"Fresh output required")
    run(a.temp,a.output)
