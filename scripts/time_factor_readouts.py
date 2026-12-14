"""One R28 benchmark arm per process, no model cache across processes."""
import argparse
import random
import resource
from datetime import datetime,timezone
from time import perf_counter

import torch
from factor_readouts import *
from run_context_applicability import load_agent, load_questions, classify_states, write
from audit_decision_diagnostics import read_rows
import json


def run(arm,rep,temp,output):
    check()
    torch.set_num_threads(2)
    meta=[m for m in load(OLD/"local-labels.json") if m["panel"]=="independent"]
    source=load(OLD/"inputs.json")
    groups={}
    for i,m in enumerate(meta):
        groups.setdefault(m["request"],[]).append(i)
    require(len(groups)==72 and len(meta)==336,"Request drift")
    states0=[json.loads(source[m["index"]]["state"]) for m in meta]
    if arm!="native":
        pairs=load(temp/"pairs.json")
        require([x["id"] for x in pairs]==[m["id"] for m in meta],"Order mismatch")
        prepared=[(x["q"],x["h"]) for x in pairs]
    else:
        prepared=states0
    start=datetime.now(timezone.utc).isoformat()
    t=perf_counter()
    agent=load_agent(MODEL,"mps")
    require(next(agent.model.encoder.parameters()).dtype==torch.float32,"Wrong precision")
    torch.mps.synchronize()
    loaded=perf_counter()
    if arm=="native":
        questions=load_questions(MODEL/"schema.json")
        digest=sha(MODEL/"schema.json")
    else:
        path=temp/(arm+".json")
        heads={k:(np.asarray(w),np.asarray(b)) for k,(w,b) in load(path).items()}
        digest=sha(path)
    ready=perf_counter()
    def one(indices):
        batch=[prepared[i] for i in indices]
        begin=perf_counter()
        if arm=="native":
            results,timing=classify_states(agent,questions,batch,None,8)
            require(not timing["truncated_rows"] and len(results)==len(batch),"Native truncation")
            pred=[r["action"] for r in results]
        else:
            pred=predict(agent,heads,batch,arm)
        torch.mps.synchronize()
        elapsed=perf_counter()-begin
        return dict(indices=indices,pred=pred,seconds=elapsed,driver=torch.mps.driver_allocated_memory())
    order=list(groups.values())
    warm=[one(g) for g in order[:5]]
    random.Random(2801+rep).shuffle(order)
    requests=[one(g) for g in order]
    print(arm,rep,"complete requests",round(sum(v["seconds"] for v in requests),2),flush=True)
    items=[]
    if rep==0:
        order=list(range(len(meta)))
        random.Random(2803).shuffle(order)
        items=[one([i]) for i in order]
    write(output,dict(plan=sha(PLAN),code=sha(__file__),common=sha(Path(__file__).with_name("factor_readouts.py")),
                      start=start,arm=arm,rep=rep,device=str(agent.device),dtype="float32",head=digest,
                      model_load=loaded-t,head_load=ready-loaded,warmup=warm,requests=requests,items=items,
                      rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(arm,rep,"done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("native","r27","r28"))
    p.add_argument("rep",type=int,choices=(0,1))
    p.add_argument("temp",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    require(not a.output.exists(),"Output already exists")
    run(a.arm,a.rep,a.temp,a.output)
