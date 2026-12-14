"""R26 frozen Text2Vec encoder with two shared readouts. No test or challenge files."""
import argparse
import platform
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

from audit_consumer_decisions import latency
from build_object_isolation import PLAN, prior
from object_isolation_metrics import truth, score
from replay_context_studies import write
from run_consumer_decisions import require, sha
from validate_context_sources import natural, archived
from validate_cached_semantic_encoder import load_cached_model, encoded
from validate_evidence_sufficiency import SNAPSHOT

MODES=("full","shared","separate","hybrid")


def segments(c, whole):
    for j,obj in enumerate(c["options"]):
        source=[c["evidence"]] if whole else c["evidence"].splitlines()
        for s in source:
            if whole or obj in s:
                marked=s.replace(obj,"〔目标〕").replace(c["options"][1-j],"〔对照〕")
                yield j,s,(marked,None)


def fit(x,y):
    x=x.astype(np.float64)
    yy=np.asarray(y,dtype=bool)
    require(yy.any() and not yy.all(),"Constant target")
    w=np.where(yy,.5/yy.sum(),.5/(~yy).sum())
    mean=w@x
    h=x-mean
    lhs=(h.T*w)@h
    lhs.flat[::len(lhs)+1]+=.001
    beta=np.linalg.solve(lhs,(h.T*w)@np.where(yy,1.,-1.))
    return beta,float(mean@beta)


def train(encoder,cases,whole):
    sources={r[0]:r[3:5] for r in natural.TRAIN}
    features,y,z=[],[],[]
    for c in cases:
        choices,rules=sources[c["family"]]
        for j,s,pair in segments(c,whole):
            features.append(pair)
            y.append(j==c["current"] and (whole or s==choices[j]))
            z.append(j in c["valid"] and (whole or s==rules[j]))
    x=encoder(features)
    return (fit(x,y),fit(x,z)),dict(rows=len(x),unique=len(set(features)),selected=sum(y),rules=sum(z))


def infer(c,mode,encoder,heads):
    pieces=[] if mode=="full" else list(segments(c,False))
    full=list(segments(c,True)) if mode in ("full","hybrid") else []
    parts=pieces+full
    keys=[a[2] for a in parts]
    x=encoder(keys)
    other=encoder(keys) if mode=="separate" else x
    outputs=[]
    for k,features in enumerate((x,other)):
        whole=mode=="full" or (mode=="hybrid" and k==1)
        beta,bias=heads[whole][k]
        logits=features@beta-bias
        scores=[None,None]
        for idx,((j,_,_),value) in enumerate(zip(parts,logits,strict=True)):
            if whole!=(idx>=len(pieces)):
                continue
            scores[j]=float(value) if scores[j] is None else max(scores[j],float(value))
        outputs.append(scores)
    chosen=[j for j,s in enumerate(outputs[0]) if s is not None and s>=0]
    obj=chosen[0] if len(chosen)==1 else None
    rules=[s is not None and s>=0 for s in outputs[1]]
    return obj,rules,outputs,len(set(keys))


def run(reverse):
    prior()
    archived()
    train_cases=natural.panel(natural.TRAIN)
    dev=natural.panel(natural.DEVELOPMENT)
    require(len(train_cases)==len(dev)==64 and
            not {x["family"] for x in train_cases}&{x["family"] for x in dev},"Family separation")
    require(torch.backends.mps.is_available(),"Requires host MPS")
    torch.set_num_threads(2)
    started=perf_counter()
    model,tok,weights,limit=load_cached_model(SNAPSHOT,"mps")
    torch.mps.synchronize()
    load_s=perf_counter()-started
    def encoder(keys):
        # No cross-request feature cache. Each hot mini-batch fits one forward.
        return encoded(model,tok,keys,{},"mps",limit)
    started=perf_counter()
    first=encoder([("〔目标〕",None)])
    cold_encoder_s=perf_counter()-started
    started=perf_counter()
    heads,training={},{}
    for whole in (False,True):
        heads[whole],training["full" if whole else "passage"]=train(encoder,train_cases,whole)
    fit_s=perf_counter()-started
    forward=[0]
    def count(*args):
        forward[0]+=1
    hook=model.register_forward_hook(count)
    arms={}
    for mode in (reversed(MODES) if reverse else MODES):
        records=[]
        warm=[]
        peak=0
        for i,c in enumerate(dev[:5]+dev):
            forward[0]=0
            start=perf_counter()
            obj,rules,raw,n=infer(c,mode,encoder,heads)
            seconds=perf_counter()-start
            require(forward[0]==(2 if mode=="separate" else 1),"Forward count")
            peak=max(peak,torch.mps.driver_allocated_memory())
            if i<5:
                warm.append(seconds)
            else:
                records.append(dict(**truth(c,obj,rules),scores=raw,seconds=seconds,
                                    sequences=n,forwards=forward[0]))
        arms[mode]=dict(metrics=score(records),driver_peak=peak,warmup=warm,
                        speed=latency([r["seconds"] for r in records]),rows=records)
    hook.remove()
    require(all(a["scores"]==b["scores"] for a,b in zip(arms["shared"]["rows"],arms["separate"]["rows"],strict=True)),
            "Different outputs for duplicated encoder")
    return dict(plan=sha(PLAN),runner=sha(__file__),device="mps",dtype="float32",ridge="cpu-float64",
                torch=torch.__version__,python=platform.python_version(),weights=weights,dim=first.shape[1],
                load_seconds=load_s,cold_encoder_seconds=cold_encoder_s,fit_seconds=fit_s,training=training,
                reverse=reverse,arms=arms)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=run(args.reverse)
    write(args.output,result)
    for k,v in result["arms"].items():
        print(k,v["metrics"]["objects"],v["metrics"]["actions"],v["metrics"]["core"],v["speed"]["p95_ms"])
