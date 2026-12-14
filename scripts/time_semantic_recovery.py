"""R30 matched eager timings, one process for one pass."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import resource
from time import perf_counter

import numpy as np
import torch

from semantic_recovery import (verify, load, sha, write, require, scores, MODEL,
                               load_agent, embed, states, apply, old)
from run_context_applicability import OLD


def predict(heads,binary,x,present):
    q,j = x[::2],x[1::2]
    gate = np.asarray(present)&(apply(heads,q,"T")>=0)&(apply(heads,j,"J")>=0)
    result = np.where(gate[:,None],apply(heads,j,"Joint"),apply(heads,q,"W")).argmax(axis=1)
    if binary is not None:
        _,r = scores(binary,q,j,present)
        result[r<0] = old.LABELS.index("clarify")
    return [[old.LABELS[v],bool(g)] for v,g in zip(result,gate,strict=True)]


def run(root,temp,arm,rep):
    fit = verify(temp)
    bh = sha(temp/"binary.json")
    require(bh==load(root/"fit.json")["binary"],"Binary weights changed")
    pairs = load(temp/"pairs.json")
    meta = [r for r in load(OLD/"local-labels.json") if r["panel"]=="independent"]
    groups = {}
    for i,r in enumerate(meta):
        groups.setdefault(r["request"],[]).append(i)
    groups = list(groups.values())
    torch.set_num_threads(2)
    start = datetime.now(timezone.utc).isoformat()
    t = perf_counter()
    agent = load_agent(MODEL,"mps")
    require(next(agent.model.encoder.parameters()).dtype==torch.float32,"Precision")
    heads = {k:(np.asarray(w),np.asarray(b)) for k,(w,b) in load(temp/"heads.json").items()
             if k in ("W","T","J","Joint")}
    binary = None
    if arm!="W":
        w,b = load(temp/"binary.json")[arm]
        binary = np.asarray(w),b
    torch.mps.synchronize()
    elapsed = perf_counter()-t
    def measure(indices):
        part = [pairs[i] for i in indices]
        t = perf_counter()
        x = embed(agent,[r for q,h in part for r in (states(q),states(h,q))])
        answers = predict(heads,binary,x,[bool(h) for q,h in part])
        torch.mps.synchronize()
        return dict(indices=indices,answers=answers,seconds=perf_counter()-t,
                    driver=torch.mps.driver_allocated_memory())
    warm = [measure(g) for g in groups[:5]]
    random.Random(2801+rep).shuffle(groups)
    hot = [measure(g) for g in groups]
    ids = list(range(len(pairs))) if rep==0 else []
    random.Random(2803).shuffle(ids)
    items = [measure([i]) for i in ids]
    write(root/f"{arm}-{rep}.json",dict(arm=arm,rep=rep,device=str(agent.device),load=elapsed,start=start,
          heads=fit["heads"],binary=bh,code=sha(__file__),warm=warm,hot=hot,items=items,
          rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(arm,rep,"done",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("temp",type=Path)
    p.add_argument("arm",choices=("W","DR","DL"))
    p.add_argument("rep",type=int,choices=(0,1))
    a = p.parse_args()
    run(a.root,a.temp,a.arm,a.rep)
