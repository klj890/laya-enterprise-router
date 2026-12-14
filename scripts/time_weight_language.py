"""R29. One process per fixed-W schedule, plus separate language observations."""
import argparse
from datetime import datetime,timezone
import random
import resource
from time import perf_counter
import torch

from weight_language import *
from run_context_applicability import load_questions, classify_states, OLD


def schedule(heads,encode,pairs,arm):
    if arm=="serial":
        return [schedule(heads,encode,[pair],"eager")[0] for pair in pairs]
    if arm=="eager":
        x=encode([r for q,h in pairs for r in (states(q),states(h,q))])
        q,j=x[::2],x[1::2]
    elif arm=="lazy":
        q=encode([states(task) for task,h in pairs])
    else:
        raise ValueError("Unknown schedule")
    body=apply(heads,q,"W")
    t=apply(heads,q,"T")
    eligible=[i for i,(_,h) in enumerate(pairs) if h and t[i]>=0]
    if arm=="lazy":
        j=encode([states(pairs[i][1],pairs[i][0]) for i in eligible]) if eligible else None
    mask=[False]*len(pairs)
    if j is not None:
        joint=apply(heads,j,"Joint")
        relevance=apply(heads,j,"J")
        for n,i in enumerate(eligible):
            k=n if arm=="lazy" else i
            if relevance[k]>=0:
                mask[i]=True
                body[i]=joint[k]
    return [(LABELS[int(a)],g) for a,g in zip(body.argmax(axis=1),mask)]


def benchmark(agent,heads,pairs,groups,arm,rep):
    def measure(indices):
        rows=[pairs[i] for i in indices]
        sizes=[]
        def encode(batch):
            sizes.append(len(batch))
            return embed(agent,batch)
        t=perf_counter()
        answers=schedule(heads,encode,rows,arm)
        torch.mps.synchronize()
        took=perf_counter()-t
        return dict(indices=indices,answers=answers,sizes=sizes,seconds=took,
                    driver=torch.mps.driver_allocated_memory())
    warm=[measure(g) for g in groups[:5]]
    random.Random(2801+rep).shuffle(groups)
    hot=[measure(g) for g in groups]
    items=list(range(len(pairs))) if rep==0 else []
    random.Random(2803).shuffle(items)
    return dict(warm=warm,hot=hot,items=[measure([i]) for i in items])


def probes(agent,heads):
    questions=load_questions(MODEL/"schema.json")
    # Only the two visible fields cross into the scorer.
    data=[(r["q"],r["h"]) for r in language()]
    def measure(i,native):
        q,h=data[i]
        t=perf_counter()
        if native:
            messages=states(h,q)["state"] if h else states(q)["state"]
            rows,stats=classify_states(agent,questions,[messages],None,1)
            require(not stats["truncated_rows"] and len(rows)==1,"Native probe failure")
            rec=dict(native=rows[0]["action"],p=rows[0]["probabilities"])
        else:
            x=embed(agent,[states(q),states(h,q)])
            rec=readout(heads,x[:1],x[1:],[h])[0]
            rec["choices"]={k:action(rec,k)[0] for k in ARMS}
        torch.mps.synchronize()
        return dict(index=i,seconds=perf_counter()-t,**rec)
    ids=list(range(len(data)))
    random.Random(2901).shuffle(ids)
    warm=[[measure(i,flag) for flag in (True,False)] for i in ids[:5]]
    rows=[]
    for n,i in enumerate(ids):
        pair={("native" if flag else "linear"):measure(i,flag) for flag in ([True,False] if n%2 else [False,True])}
        rows.append(pair)
    return dict(warm=warm,observations=rows)


def run(root,temp,arm,rep):
    verify()
    fit=validate_heads(root)
    require(sha(temp/"heads.json")==fit["heads"] and sha(temp/"pairs.json")==fit["pairs"],"Temporary input drift")
    pairs=load(temp/"pairs.json")
    meta=[m for m in load(OLD/"local-labels.json") if m["panel"]=="independent"]
    groups={}
    for i,m in enumerate(meta):
        groups.setdefault(m["request"],[]).append(i)
    torch.set_num_threads(2)
    start=datetime.now(timezone.utc).isoformat()
    t=perf_counter()
    agent=load_agent(MODEL,"mps")
    require(next(agent.model.encoder.parameters()).dtype==torch.float32,"Unexpected precision")
    params=load(temp/"heads.json")
    heads={k:(np.asarray(w),np.asarray(b)) for k,(w,b) in params.items()
           if arm=="language" or k in ("W","T","J","Joint")}
    torch.mps.synchronize()
    elapsed=perf_counter()-t
    rows=probes(agent,heads) if arm=="language" else benchmark(agent,heads,pairs,list(groups.values()),arm,rep)
    write(root/f"{arm}-{rep}.json",dict(**rows,arm=arm,rep=rep,start=start,load=elapsed,device=str(agent.device),
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,heads=fit["heads"],code=sha(__file__)))
    print(arm,rep,"done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("temp",type=Path)
    p.add_argument("arm",choices=("serial","eager","lazy","language"))
    p.add_argument("rep",type=int,choices=(0,1))
    args=p.parse_args()
    run(args.root,args.temp,args.arm,args.rep)
