"""R29 frozen weight and language study. Probes are development only."""
from collections import Counter
from pathlib import Path
import numpy as np

from factor_readouts import (ROOT, R27, EVIDENCE, LABELS, PLAN as PREVIOUS, check, sha,
                              linear, apply, group_centers, states, embed, MODEL, require, load)
from run_factor_readouts import prepare, fold_index, write, panel_hash, EVAL, load_agent

PRIOR=EVIDENCE/"factor-readouts-2026-12-12"
LOCK="cdf0a4f725a3c03894425d0bfdbef85faca96b50ef0faddabb89484244c8960f"
PLAN=ROOT/"docs/plans/2026-12-12-weight-language.md"
CASES=PLAN.with_name(PLAN.stem+"-cases.json")
TEXT="27293d0efebce2351bbe743e180386e24234a95ff16d8b30b9437bb52bc17ca6"
ARMS=("Q","Center","W")
KINDS=("clean","typo","spoken","mixed","mixed_typo","missing","mixed_missing","broken","restored")


def verify():
    check()
    require(sha(PRIOR/"manifest.json")==LOCK and sha(CASES)==TEXT,"R28 or probe drift")
    for p,d in load(PRIOR/"manifest.json").items():
        require(sha(ROOT/p)==d,p)


def language():
    probes=[]
    for family,gold,note,*examples in load(CASES):
        require(len(examples)==9 and gold in LABELS[:2],"Malformed family")
        for k,q in zip(KINDS,examples[:8]+[examples[5]],strict=True):
            h=examples[8] if k=="restored" else ""
            label="clarify" if k in ("missing","mixed_missing","broken") else gold
            probes.append(dict(family=family,kind=k,action=label,q=q,h=h))
    require(len({(r["q"],r["h"]) for r in probes})==len(probes)==108,"Duplicate probe")
    return probes


def fit(x,rows,templates):
    require(all(r["split"]=="train" for r in rows),"Non-training data")
    weighted=[dict(r,request_id=templates[r["id"]]) for r in rows]
    cx,reps=group_centers(x,rows,templates)
    heads=dict(Q=linear(x,rows),Center=linear(cx,reps),W=linear(x,weighted))
    groups=sorted(set(r["request_id"] for r in weighted))
    require(len(groups)==len(cx),"Template alignment")
    lookup={k:i for i,k in enumerate(groups)}
    gid=np.array([lookup[r["request_id"]] for r in weighted])
    counts=np.bincount(gid)
    w=1./(len(groups)*counts[gid])
    y=np.eye(3)[[LABELS.index(r["label"]) for r in reps]]
    require(np.allclose(np.bincount(gid,weights=w),1./len(groups)),"Unequal weights")
    loss={}
    for key in ARMS:
        pred=apply(heads,x,key)
        cp=apply(heads,cx,key)
        lw=float(w@np.sum((pred-y[gid])**2,axis=1))
        lc=float(np.mean(np.sum((cp-y)**2,axis=1)))
        variance=float(w@np.sum((pred-cp[gid])**2,axis=1))
        require(abs(lw-lc-variance)<1e-9,"F91")
        loss[key]=dict(full=lw,centers=lc,variance=variance,residual=lw-lc-variance)
    return heads,dict(groups=dict(zip(groups,counts.tolist())),loss=loss)


def readout(heads,q,j,present):
    out={k:apply(heads,q,k) for k in (*ARMS,"T")}
    out.update({k:apply(heads,j,k) for k in ("J","Joint")})
    require(all(np.isfinite(x).all() for x in out.values()),"Invalid scores")
    return [dict(present=bool(p),**{k:v[i].tolist() for k,v in out.items()}) for i,p in enumerate(present)]


def action(row,k):
    gate=row["present"] and row["T"]>=0 and row["J"]>=0
    return LABELS[int(np.argmax(row["Joint" if gate else k]))],gate


def validate_heads(root):
    current=load(root/"fit.json")
    require(current["plan"]==sha(PLAN) and current["common"]==sha(__file__) and
            current["code"]==sha(Path(__file__).with_name("fit_weight_language.py"))
            and current["cases"]==TEXT and current["prior"]==LOCK,"Fit drift")
    return current
