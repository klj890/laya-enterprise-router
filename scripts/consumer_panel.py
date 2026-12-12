"""Build the R24 label-free text-only payload. All evaluation metadata stays local."""
import argparse
import json
from collections import Counter
from pathlib import Path

from audit_context_record import check, read
from replay_context_studies import ROOT, EVIDENCE, digest, write

PLAN = ROOT/"docs/plans/2026-12-12-consumer-decisions.md"
SIZES = dict(short=240,long=370,binding=384,free=64,independent=336,direct=28,C_dev=32,N_dev=64)
SCHEMA = "7dcf45a71655f0e2a6b336cf88d701aab79bb7b51090cf05333f27a37950e4ea"


def build():
    from laya.common import serialize_state
    from validate_context_sources import base, archived, R21
    path = EVIDENCE/"context-residual-2026-12-12/results.json"
    check(digest(path)==R21 and digest(ROOT/"schema.json")==SCHEMA,"Prior record drift")
    saved = read(path)
    data,_,_,_ = base.load()
    extra,pairs = archived()
    texts,meta = [],[]
    for key,size in SIZES.items():
        items = extra[key] if key in extra else data[key]
        check(len(items)==size,"Panel count drift")
        for i,row in enumerate(items):
            check(row["split"] in ("validation","dev"),"Not a development row")
            if key in extra:
                task,history = pairs[key][i]
                state = [dict(role="user",content=v) for v in (history,task)]
            else:
                state = row["state"]
                prior = saved["metadata"][key][i]
                check((row["id"],row["label"],row["scenario_family_id"])==
                      (prior["id"],prior["gold"],prior["family"]),"Panel drift")
            check(all(set(m)=={"role","content"} and isinstance(m["content"],str) for m in state),
                  "Unexpected message fields")
            index = len(texts)
            texts.append(dict(index=index,state=serialize_state(state)))
            meta.append(dict(index=index,panel=key,id=row["id"],family=row["scenario_family_id"],
                             request=row["request_id"],gold=row["label"],execution=row["expected_execution"],
                             **{k:row[k] for k in ("variant","domain","is_focus") if k in row}))
    check(Counter(row["panel"] for row in meta)==SIZES,"Wrong support")
    check(len({(m["panel"],m["id"]) for m in meta})==len(meta),"Duplicate record")
    return texts,meta


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    inputs,meta = build()
    args.out.mkdir(exist_ok=False,parents=True)
    write(args.out/"inputs.json",inputs)
    write(args.out/"local-labels.json",meta)
    audit = dict(plan=digest(PLAN),code=digest(Path(__file__)),schema=SCHEMA,
                 inputs=digest(args.out/"inputs.json"),local_labels=digest(args.out/"local-labels.json"),
                 counts=SIZES)
    write(args.out/"panel.json",audit)
    print(audit)
