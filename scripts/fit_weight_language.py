"""Fit the R29 readouts and reproduce both R28 controls, without training on probes."""
import argparse
from time import perf_counter
import torch

from weight_language import *


def run(out,temp):
    verify()
    torch.set_num_threads(2)
    timings={}
    def measure(key,fn,*args):
        start=perf_counter()
        value=fn(*args)
        timings[key]=perf_counter()-start
        return value
    data,pairs,inputs,body,ctx,labels,templates=measure("prepare",prepare)
    require(set(r["scenario_family_id"] for r in body+ctx).isdisjoint(
        r["family"] for r in language()),"New family overlap")
    known={m["content"] for rows in inputs.values() for r in rows for m in r["state"]}
    known.update(s for name in (*EVAL,"origin","C_train","N_train") for item in pairs[name] for s in item)
    require(not known.intersection(s for r in language() for s in (r["q"],r["h"]) if s),"Prompt overlap")
    agent=measure("load",load_agent,MODEL,"mps")
    require(next(agent.model.encoder.parameters()).dtype==torch.float32,"Unexpected precision")
    measure("first",embed,agent,inputs["Q"][:1])
    x=measure("train_q",embed,agent,inputs["Q"])
    slots=fold_index(data["coverage"])+[-1]*len(data["long_train"])
    folds=[]
    for f in range(6):
        tr,ev=([i for i,v in enumerate(slots) if (v==f)==flag] for flag in (False,True))
        require(not {templates[body[i]["id"]] for i in tr}&{templates[body[i]["id"]] for i in ev},
                "Held template leaked")
        model,_=fit(x[tr],[body[i] for i in tr],templates)
        scores={k:apply(model,x[ev],k) for k in ARMS}
        folds.extend(dict(id=body[i]["id"],fold=f,gold=body[i]["label"],family=body[i]["scenario_family_id"],
                          **{k:scores[k][j].tolist() for k in ARMS}) for j,i in enumerate(ev))
    heads,record=measure("fit",fit,x,body,templates)
    def background():
        return dict(T=linear(embed(agent,inputs["T"]),labels=labels[:len(inputs["T"])]),
                    J=linear(embed(agent,inputs["J"]),labels=labels),
                    Joint=linear(embed(agent,[states(h,q) for q,h in pairs["origin"]]),ctx))
    heads.update(measure("background",background))
    print("Train rows and groups",len(body),len(record["groups"]),flush=True)
    write(temp/"heads.json",{k:[v.tolist() for v in val] for k,val in heads.items()})
    write(temp/"pairs.json",pairs["independent"])
    def project(part):
        q=embed(agent,[states(a) for a,b in part])
        j=embed(agent,[states(b,a) for a,b in part])
        return readout(heads,q,j,[h for a,h in part])
    results={}
    for name in EVAL:
        scored=measure(name,project,pairs[name])
        for r,m in zip(scored,data[name],strict=True):
            r["id"]=m["id"]
        results[name]=scored
        print(name,len(scored),flush=True)
    write(out,dict(plan=sha(PLAN),cases=sha(CASES),common=sha(Path(__file__).with_name("weight_language.py")),
                   code=sha(__file__),prior=LOCK,torch=torch.__version__,device=str(agent.device),dtype="float32",
                   heads=sha(temp/"heads.json"),pairs=sha(temp/"pairs.json"),times=timings,
                   train=record,folds=folds,panels=results))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("temp",type=Path)
    a=p.parse_args()
    run(a.output,a.temp)
