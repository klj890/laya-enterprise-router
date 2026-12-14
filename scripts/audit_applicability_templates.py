"""Post hoc exact task concentration check, after scoring, with no retraining."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from run_context_applicability import (OLD, load, write, require, material, query, panel_hash)


def concentration(root):
    data, _, pairs, _ = material()
    scores = load(root/"results.json")["panels"]["independent"]
    tasks = pairs["independent"]
    require(panel_hash(tasks)==load(root/"local.json")["pairs"]["independent"],"Query drift")
    meta = [m for m in load(OLD/"local-labels.json") if m["panel"]=="independent"]
    train = data["coverage"] + data["long_train"]
    require(all(r["split"]=="train" for r in train), "Training text only")
    counts = defaultdict(Counter)
    for row in train:
        counts[query(row)][row["label"]] += 1
    groups = defaultdict(list)
    for i,(m,key,(q,h)) in enumerate(zip(meta,scores["ids"],tasks,strict=True)):
        require(m["id"]==key, "Misaligned actions")
        groups[q].append(i)
    results = []
    for q,indices in groups.items():
        conf = Counter(meta[i]["gold"]+"_"+scores["actions"]["G"][i] for i in indices)
        results.append(dict(task=q, n=len(indices),families=len({meta[i]["family"] for i in indices}),
                            training=counts.get(q,{}), actions=conf, ids=[meta[i]["id"] for i in indices]))
    return dict(by_task=results, clarify_train={q:v for q,v in counts.items() if v["clarify"]},
                train_n=len(train),train_distinct=len(counts),dev_distinct=len(groups),
                overlap=sum(q in counts for q in groups))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    write(args.output,concentration(args.root))
