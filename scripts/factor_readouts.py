"""R28 frozen linear heads and actions. No evaluation metadata in prediction."""
from pathlib import Path
import numpy as np

from run_context_applicability import (EVIDENCE, ROOT, MODEL, LABELS, OLD, load, sha, require,
                                       verify, states, embed, fit_readout, fit_relevance_scores)
from validate_template_transfer import group_centers

PLAN = ROOT/"docs/plans/2026-12-12-factor-readouts.md"
R27 = EVIDENCE/"context-applicability-2026-12-12"
LOCK = "f4ef999539700f60e89899239236707fe5968594cd1b5885640a22bc49a6f1cb"


def check():
    verify()
    require(sha(R27/"manifest.json")==LOCK, "R27 manifest changed")
    for p,d in load(R27/"manifest.json").items():
        require(sha(ROOT/p)==d,p)
    for line in (OLD/"laya.sha256").read_text().splitlines():
        d,p=line.split()
        require(sha(ROOT/p)==d,p)


def linear(x, rows=None, labels=None):
    # Extract the affine map from the project's existing CPU FP64 readouts.
    if rows is not None:
        require(all(r.get("split","train")=="train" for r in rows),"Non-training row")
        head=fit_readout(x,rows)
    else:
        head=fit_relevance_scores(x,np.asarray(labels,dtype=bool))
    bias=head(np.zeros((1,x.shape[1])))[0]
    w=head(np.eye(x.shape[1]))-bias
    require(np.allclose(x@w+bias,head(x),rtol=0,atol=1e-10),"Affine reconstruction")
    return w,bias


def body_heads(x,raw,rows,templates):
    require(all(r["split"]=="train" for r in rows),"Training only")
    centers,reps=group_centers(x,rows,templates)
    y=np.array([r["label"] for r in reps])
    non=y!="clarify"
    return dict(Q=linear(x,rows),Raw=linear(raw,rows),Center=linear(centers,reps),
                missing=linear(centers,labels=~non),
                retrieve=linear(centers[non],labels=y[non]=="retrieve"))


def apply(heads,x,name):
    w,b=heads[name]
    return x@w+b


def predict_body(heads,x,raw=None):
    out={k:apply(heads,x,k) for k in ("missing","retrieve")}
    if raw is not None:
        out.update(Q=apply(heads,x,"Q"),Raw=apply(heads,raw,"Raw"),Center=apply(heads,x,"Center"))
    return out


def actions(s):
    def choice(a):
        return LABELS[int(np.argmax(a))]
    out={k:choice(s[k]) for k in ("Q","Raw","Center","H","Joint","CN") if k in s}
    if "missing" in s:
        out["P"]="clarify" if s["missing"]>=0 else ("retrieve" if s["retrieve"]>=0 else "skip")
    if "B" in s:
        out["BS"]="clarify" if s["B"]<0 else ("skip" if s["S"]>=0 else "retrieve")
    return out


def gate(s):
    return s["present"] and s["T"]>=0 and s["J"]>=0


def pack(values):
    require(all(np.isfinite(v).all() for v in values.values()),"Nonfinite scores")
    return [{k:v.tolist() for k,v in zip(values,row)} for row in zip(*values.values(),strict=True)]


def score(heads,q,j,h=None,raw=None):
    out=dict(T=apply(heads,q,"T"),J=apply(heads,j,"J"))
    if "missing" in heads:
        out.update(predict_body(heads,q,raw))
        for k in ("B","S","Joint","CN"):
            if k in heads:
                out[k]=apply(heads,j,k)
    else:
        out["Q"]=apply(heads,q,"Q")
    if h is not None:
        out["H"]=apply(heads,h,"H")
    return pack(out)


def predict(agent,heads,pairs,arm):
    stride=3 if arm=="r27" else 2
    batch=[]
    for q,h in pairs:
        batch.extend((states(q),states(h,q)))
        if stride==3:
            batch.append(states(h))
    x=embed(agent,batch)
    scores=score(heads,x[::stride],x[1::stride],x[2::stride] if stride==3 else None)
    a,b=("Q","H") if stride==3 else ("P","BS")
    return [actions(s)[b if gate(dict(s,present=bool(pair[1]))) else a]
            for s,pair in zip(scores,pairs,strict=True)]
