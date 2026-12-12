"""R23. Frozen encoder, historical train partitions only, fixed evaluation dispatch."""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import validate_context_residual as base
import validate_crossed_clarification_factors as crossed
import validate_natural_rule_factors as natural
from audit_context_record import check, read
from audit_long_studies import verify
from replay_context_studies import ROOT, EVIDENCE, digest, write
from run_research_record import execute


NAME = "context-sources"
PLAN = ROOT/f"docs/plans/2026-12-12-{NAME}.md"
R21 = "97d98e32291392e4383b52dbd4c18e7e0f1018531c17cc741120a95d99e9a0fa"
LOCKS = {"crossed-clarification":"7240d08e7c5e01dfca3aeb732a52e92550b58f925e0ff46cdb033b343f7dbcce",
         "natural-rule":"265e2fd2517ea6174a4e04022dbd8a3c5aad899d444b52f8ab69a36e45d0e54d"}
SETS = ("O","C","N","OC","ON","CN","OCN")
TRAIN = dict(O="train",C="C_train",N="N_train")


def archived():
    data,pairs = {},{}
    for name,lock in LOCKS.items():
        path = EVIDENCE/f"{name}-factors-development-2026-11-29.json"
        check(digest(path)==lock,"Archived source drift")
        ref = read(path)
        c = name=="crossed-clarification"
        module = crossed if c else natural
        for split,frames in (("train",module.TRAIN),("dev",module.DEVELOPMENT)):
            rows = module.panel(frames)
            key = ("C" if c else "N")+"_"+split
            if c:
                expected = ref["train_sha256" if split=="train" else "development_sha256"]
                check(crossed.digest([asdict(r) for r in rows])==expected,"Crossed rows changed")
            else:
                expected = ref["training" if split=="train" else "development"]["sha256"]
                check(natural.digest(rows)==expected,"Natural rows changed")
            data[key],pairs[key] = [],[]
            for r in rows:
                if c:
                    family = f"{key}-{r.family}"
                    variant = f"{int(r.bound)}{int(r.sufficient)}"
                    q,h,gold = r.task,r.binding+"\n"+r.material,r.label
                else:
                    family = "N-"+r["family"]
                    variant = r["variant"]
                    q,h,gold = r["task"],r["evidence"],r["label"]
                uid = family+"-"+variant
                data[key].append(dict(id=uid,request_id=uid,conversation_id=uid,scenario_family_id=family,
                                      variant=variant,split=split,label=gold,
                                      expected_execution="direct" if gold=="skip" else gold))
                pairs[key].append((q,h))
    return data,pairs


def isolation(pairs):
    tokens = {k:{"".join(s.split()).casefold() for q,h in v for s in (q,h,*h.splitlines()) if s.strip()}
              for k,v in pairs.items()}
    report = {}
    for k in TRAIN.values():
        for j in tokens:
            if k!=j:
                report[k+"/"+j] = len(tokens[k]&tokens[j])
    check(not any(report.values()),"Task, history or passage overlap")
    return report


def fit(inputs, features, arm, sources):
    rows = [r for s in sources for r in inputs[TRAIN[s]]]
    check(len(set(r["request_id"] for r in rows))==len(rows) and
          all(r["split"]=="train" for r in rows),"Invalid fit rows")
    x = np.concatenate([features[TRAIN[s]][arm] for s in sources])
    model = base.fit_readout(x,rows)
    return {k:model(v[arm]).tolist() for k,v in features.items() if k not in TRAIN.values()}


def main(args):
    if args.output_dir:
        return execute(args.output_dir.resolve(),NAME,Path(__file__).resolve(),args.device)
    torch.set_num_threads(2)
    times = {}
    reference,log = verify("context-residual","")
    check(log["result_sha256"]==R21,"R21 drift")
    inputs,pairs,old,gate = base.timed(times,"inputs",base.load)
    extra,more = base.timed(times,"archived",archived)
    inputs.update(extra)
    pairs.update(more)
    overlap = isolation(pairs)
    for field in ("scenario_family_id","conversation_id","id"):
        seen = {r[field] for k in TRAIN.values() for r in inputs[k]}
        check(seen.isdisjoint(r[field] for k,rows in inputs.items() if k not in TRAIN.values()
                              for r in rows if field in r),"Split drift")
    model,tok,sha,limit = base.timed(times,"load",base.load_cached_model,base.SNAPSHOT,args.device)
    check(reference["model_sha256"]==sha,"Encoder changed")
    cache = {}
    def encode(keys):
        return base.encoded(model,tok,keys,cache,args.device,limit)
    base.timed(times,"first_batch",encode,pairs["train"][:base.BATCH_SIZE])
    cache.clear()
    features = {k:base.timed(times,"warm_"+k,base.representations,v,encode) for k,v in pairs.items()}
    results = {}
    for arm in ("H","J"):
        for sources in SETS:
            name = arm+"/"+sources
            values = base.timed(times,"fit_"+name,fit,inputs,features,arm,sources)
            result = base.evaluate(arm if sources=="O" else name,
                                   {k:values[k] for k in base.EVAL},inputs,old,gate)
            if sources=="O":
                for k in base.EVAL:
                    check(result[k]==reference["results"][arm][k],"R21 replay drift")
            for k in ("C_dev","N_dev"):
                scores = np.asarray(values[k])
                check(np.isfinite(scores).all() and scores.shape==(len(inputs[k]),3),"Invalid scores")
                result[k] = base.score(k,inputs[k],[base.LABELS[i] for i in scores.argmax(axis=1)])
                result[k]["scores"] = values[k]
            results[name] = result
            print(name,*[v["correct"] for v in result.values()],flush=True)
    write(args.output,dict(code_sha256=digest(Path(__file__)),plan_sha256=digest(PLAN),r21=R21,
          sources=LOCKS,model_sha256=sha,device=str(next(model.parameters()).device),
          precision=str(next(model.parameters()).dtype),readout="CPU float64",ridge=base.RIDGE_PENALTY,
          batch_size=base.BATCH_SIZE,unique_encodings=len(cache),labels=list(base.LABELS),overlap=overlap,
          inputs={k:base.panel_hash(v) for k,v in pairs.items()},extra=extra,
          support={k:Counter(r["label"] for r in v) for k,v in inputs.items()},
          timing_seconds=times,results=results))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output",type=Path)
    dest.add_argument("--output-dir",type=Path)
    parser.add_argument("--device",choices=("mps","cpu"),required=True)
    main(parser.parse_args())
