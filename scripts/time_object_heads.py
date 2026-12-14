"""R26 post hoc paired timing. Keep both original process traces."""
import argparse
from pathlib import Path
from time import perf_counter
import random
import torch

from local_object_heads import SNAPSHOT, archived, natural, train, infer, encoded, load_cached_model, latency
from build_object_isolation import prior
from run_consumer_decisions import require, sha
from replay_context_studies import write


def paired():
    prior()
    archived()
    torch.set_num_threads(2)
    model,tok,weights,limit=load_cached_model(SNAPSHOT,"mps")
    def enc(keys):
        return encoded(model,tok,keys,{},"mps",limit)
    cases=natural.panel(natural.TRAIN)
    heads={False:train(enc,cases,False)[0]}
    dev=natural.panel(natural.DEVELOPMENT)
    modes=["shared","separate"]
    for c in dev[:5]:
        for m in modes:
            infer(c,m,enc,heads)
    trials=[]
    for k in range(3):
        sample=dev.copy()
        random.Random(2602+k).shuffle(sample)
        for i,c in enumerate(sample):
            pair={}
            values=[]
            for m in (modes if (k+i)%2==0 else reversed(modes)):
                start=perf_counter()
                result=infer(c,m,enc,heads)
                pair[m]=perf_counter()-start
                values.append(result)
            require(values[0]==values[1],"Paired drift")
            trials.append(dict(id=c["id"],block=k,first=next(iter(pair)),**pair))
    return dict(script=sha(__file__),weights=weights,rows=trials,
                speed={m:latency([r[m] for r in trials]) for m in modes},
                blocks=[{m:latency([r[m] for r in trials if r["block"]==j]) for m in modes} for j in range(3)],
                faster=sum(r["shared"]<r["separate"] for r in trials))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    write(args.output,paired())
