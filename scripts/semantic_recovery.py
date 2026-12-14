"""R30 frozen binary probes. No calibration or held-out data needed."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import random
from time import perf_counter
import argparse

import numpy as np
import torch

import weight_language as old
from weight_language import (MODEL, ROOT, EVIDENCE, EVAL, require, load, sha, write, states,
                             embed, linear, apply, load_agent, panel_hash, language)
from validate_context_dispatch import query, history, check_overlap, RIDGE_PENALTY
from validate_missing_arguments import load as inventory

PLAN = ROOT/"docs/plans/2026-12-12-semantic-recovery.md"
PREV = EVIDENCE/"weight-language-2026-12-12"
LOCK = "02d2b74a4a719a3973b69780a4fd3f020ac207e8a310d0a96dfb313c9fb8034a"
PANELS = (*EVAL, "C_dev", "N_dev", "language")
ARMS = tuple(k+m for k in "ABCD" for m in ("R","L"))


def verify(temp=None):
    old.verify()
    require(sha(PREV/"manifest.json")==LOCK, "R29 manifest drift")
    for path,d in load(PREV/"manifest.json").items():
        require(sha(ROOT/path)==d, path)
    fit = old.validate_heads(PREV)
    if temp is not None:
        for k in ("heads","pairs"):
            require(sha(temp/(k+".json"))==fit[k], "W input drift")
    return fit


def sample(rows):
    rng = random.Random(3001)
    families = set()
    for domain in sorted({r["domain"] for r in rows}):
        names = sorted({r["group_id"] for r in rows if r["domain"]==domain})
        require(len(names)==100, "Unexpected family count")
        families.update(rng.sample(names,25))
    ids = [i for i,r in enumerate(rows) if r["group_id"] in families]
    require(len(ids)==300 and len({(rows[i]["group_id"], rows[i]["label"]) for i in ids})==300
            and len(families)==100, "Split triplet")
    return ids


def prepare():
    data,pairs,_,body,ctx,_,_ = old.prepare()
    extra,_ = inventory()
    a,c = extra["data-v2"],extra["data-v3"]
    rows = a+c+ctx
    check_overlap(rows,[r for k in EVAL for r in data[k]])
    require(all(r["split"]=="train" for r in rows) and len(rows)==1608,"Training partition")
    prompts = [(query(r),history(r,set())) for r in a+c]+pairs["origin"]
    probes = language()
    pairs["language"] = [(r["q"],r["h"]) for r in probes]
    require(not {r["scenario_family_id"] for r in rows+body}&{r["family"] for r in probes},"Family leak")
    def norm(s):
        return "".join(s.split()).casefold()
    train = {(norm(q),norm(h)) for q,h in prompts}
    for name in PANELS:
        require(not train.intersection((norm(q),norm(h)) for q,h in pairs[name]),"Repeated state "+name)
    require(not {norm(q) for q,h in prompts}&{norm(r["q"]) for r in probes},"Language leak")
    ix = list(range(300))
    return rows,prompts,dict(A=ix,B=[300+i for i in sample(c)],C=list(range(300,1500)),
                             D=ix+list(range(1500,1608))),pairs


def sigmoid(z):
    return np.exp(-np.logaddexp(0.,-z))


def logistic(x,labels):
    y = np.asarray(labels,dtype=bool)
    require(y.any() and not y.all() and len(y)==len(x),"Both classes required")
    weights = np.where(y,0.5/y.sum(),0.5/(~y).sum())
    z = np.column_stack([x,np.ones(len(x))])
    reg = np.full(z.shape[1],RIDGE_PENALTY)
    reg[-1] = 0.
    theta = np.zeros_like(reg)
    for step in range(31):
        s = z@theta
        p = sigmoid(s)
        grad = z.T@(weights*(p-y))+reg*theta
        err = float(abs(grad).max())
        if err<1e-9:
            loss = weights@np.logaddexp(0,np.where(y,-s,s))+.5*reg@(theta**2)
            return (theta[:-1],theta[-1]), dict(steps=step,grad=err,loss=float(loss))
        if step<30:
            hessian = (z.T*(weights*p*(1-p)))@z+np.diag(reg)
            theta -= np.linalg.solve(hessian,grad)
    raise RuntimeError("Newton failed")


def fit(x,rows):
    require(len(x)==len(rows) and all(r["split"]=="train" for r in rows),"Training rows only")
    y = np.array([r["label"]!="clarify" for r in rows])
    heads,stats = {},{}
    for m in ("R","L"):
        start = perf_counter()
        head,details = (linear(x,labels=y),{}) if m=="R" else logistic(x,y)
        seconds = perf_counter()-start
        scores = x@head[0]+head[1]
        heads[m] = head
        stats[m] = dict(seconds=seconds,correct=int(((scores>=0)==y).sum()),**details)
    return heads,stats


def scores(head,q,j,present):
    w,b = head
    sq = q@w+b
    sj = j@w+b
    return sq,np.where(present,sj,sq)


def run(root,temp):
    verify(temp)
    torch.set_num_threads(2)
    started = datetime.now(timezone.utc).isoformat()
    times = {}
    def timed(k,fn,*args):
        t = perf_counter()
        result = fn(*args)
        times[k] = perf_counter()-t
        return result
    rows,prompts,parts,pairs = timed("prepare",prepare)
    agent = timed("load",load_agent,MODEL,"mps")
    require(next(agent.model.encoder.parameters()).dtype==torch.float32,"Bad precision")
    timed("first",embed,agent,[states(prompts[0][0])])
    x = timed("train",embed,agent,[states(h,q) if h else states(q) for q,h in prompts]).astype(np.float64)
    heads,training = {},{}
    for k,ix in parts.items():
        rr = [rows[i] for i in ix]
        xx = x[ix]
        params,stats = fit(xx,rr)
        heads.update({k+m:h for m,h in params.items()})
        training[k] = dict(ids=[r["id"] for r in rr],hash=panel_hash([prompts[i] for i in ix]),
            labels=Counter(r["label"] for r in rr),families=len({r["scenario_family_id"] for r in rr}),
            history=sum(bool(prompts[i][1]) for i in ix),domains=Counter(r.get("domain","unknown") for r in rr),
            by_history=Counter(str(bool(prompts[i][1]))+"_"+rows[i]["label"] for i in ix),fit=stats)
    write(temp/"binary.json",{k:[w.tolist(),float(b)] for k,(w,b) in heads.items()})
    print("Fit complete",list(heads),flush=True)
    def project(part):
        q = embed(agent,[states(a) for a,b in part])
        j = embed(agent,[states(b,a) for a,b in part])
        present = [bool(b) for a,b in part]
        out = {k:np.column_stack(scores(head,q,j,present)) for k,head in heads.items()}
        require(all(np.isfinite(v).all() for v in out.values()),"Nonfinite score")
        return dict(hash=panel_hash(part),present=present,values={k:v.tolist() for k,v in out.items()})
    panels = {}
    for k in PANELS:
        panels[k] = timed(k,project,pairs[k])
        print(k,len(pairs[k]),flush=True)
    write(root/"fit.json",dict(plan=sha(PLAN),code=sha(__file__),prior=LOCK,start=started,
          device=str(agent.device),torch=torch.__version__,precision="float32",dimension=x.shape[1],
          binary=sha(temp/"binary.json"),times=times,training=training,panels=panels))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("temp",type=Path)
    args = parser.parse_args()
    run(args.root,args.temp)
