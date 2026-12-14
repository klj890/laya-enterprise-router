"""Exploratory Center + Joint timing, kept separate from the predeclared arms."""
import argparse
from datetime import datetime,timezone
import random
import resource
from time import perf_counter

import torch
from factor_readouts import *
from run_factor_readouts import prepare,load_agent,write


def refit(temp):
    check()
    _,pairs,inputs,body,ctx,_,templates=prepare()
    agent=load_agent(MODEL,"mps")
    x=embed(agent,inputs["Q"])
    centers,rows=group_centers(x,body,templates)
    head=linear(centers,rows)
    joint=linear(embed(agent,[states(h,q) for q,h in pairs["origin"]]),ctx)
    saved=load(temp/"r27.json")
    write(temp/"center.json",dict(T=saved["T"],J=saved["J"],Center=[v.tolist() for v in head],
                                  Joint=[v.tolist() for v in joint]))


def run(rep,temp,output):
    check()
    meta=[m for m in load(OLD/"local-labels.json") if m["panel"]=="independent"]
    pairs=load(temp/"pairs.json")
    require([x["id"] for x in pairs]==[m["id"] for m in meta],"Order mismatch")
    prepared=[(x["q"],x["h"]) for x in pairs]
    groups={}
    for i,m in enumerate(meta):
        groups.setdefault(m["request"],[]).append(i)
    start=datetime.now(timezone.utc).isoformat()
    t=perf_counter()
    agent=load_agent(MODEL,"mps")
    require(next(agent.model.encoder.parameters()).dtype==torch.float32,"Wrong precision")
    torch.mps.synchronize()
    loaded=perf_counter()
    path=temp/"center.json"
    heads={k:(np.asarray(w),np.asarray(b)) for k,(w,b) in load(path).items()}
    digest=sha(path)
    ready=perf_counter()
    def one(indices):
        batch=[prepared[i] for i in indices]
        begin=perf_counter()
        x=embed(agent,[r for q,h in batch for r in (states(q),states(h,q))])
        values=pack({k:apply(heads,x[::2] if k in ("Center","T") else x[1::2],k) for k in heads})
        pred=[actions(v)["Joint" if gate(dict(v,present=bool(h))) else "Center"]
              for v,(q,h) in zip(values,batch,strict=True)]
        torch.mps.synchronize()
        elapsed=perf_counter()-begin
        return dict(indices=indices,pred=pred,seconds=elapsed,driver=torch.mps.driver_allocated_memory())
    order=list(groups.values())
    warm=[one(g) for g in order[:5]]
    random.Random(2801+rep).shuffle(order)
    requests=[one(g) for g in order]
    items=[]
    if rep==0:
        order=list(range(len(meta)))
        random.Random(2803).shuffle(order)
        items=[one([i]) for i in order]
    write(output,dict(plan=sha(PLAN),extra=sha(PLAN.with_name(PLAN.stem+"-followup.md")),
                      code=sha(__file__),common=sha(Path(__file__).with_name("factor_readouts.py")),
                      start=start,arm="center",rep=rep,device=str(agent.device),dtype="float32",head=digest,
                      values=sum(a.size for head in heads.values() for a in head),
                      model_load=loaded-t,head_load=ready-loaded,warmup=warm,requests=requests,items=items,
                      rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print("center",rep,"done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("temp",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("mode",choices=("fit","0","1"))
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.mode=="fit":
        refit(a.temp)
    else:
        run(int(a.mode),a.temp,a.target/f"center-{a.mode}.json")
