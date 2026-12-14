"""Exploratory training-reference controls for R25. No parameter selection."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import unicodedata

from audit_decision_diagnostics import read_rows
from build_decision_diagnostics import OLD, ROOT, check_old, views
from compare_consumer_decisions import load
from replay_context_studies import write
from run_consumer_decisions import LABELS, sha, require
from run_decision_diagnostics import REQUESTS

LOCKS = {"short":("data-v3","61a5af9265186fa785d347811fd531d835bd8b40899ff6629175fe6dd81460ea"),
         "long":("data-v3-long","5fdef0fb50b4efbf7e391bb879ffa83dfabe2fc33097ce96df2eb6d4c4fbae45")}


def reference(key, meta):
    name, digest = LOCKS[key]
    path = ROOT/name/"train.jsonl"
    require(sha(path)==digest, "Training drift")
    families = {m["family"] for m in meta}
    examples = []
    for r in read_rows(path):
        require(r["split"]=="train" and r["scenario_family_id"] not in families, "Family overlap")
        if key=="short":
            examples.append((r["state"][-1]["content"],r["label"]))
        else:
            examples.extend((x["text"],x["gold_action"]) for x in r["subtasks"])
    return examples


def marks(text):
    return "".join(t for t in text if unicodedata.category(t).startswith("P"))


def grams(text):
    han = views(text)["han"]
    return {han[j:j+3] for j in range(len(han)-2)}


def majority(labels):
    counts = Counter(labels)
    return max(LABELS,key=lambda k:counts[k])


def match(examples):
    patterns, index = defaultdict(list),defaultdict(list)
    texts, labels = zip(*examples,strict=True)
    lengths = []
    for i,(text,y) in enumerate(examples):
        patterns[marks(text)].append(y)
        tokens = grams(text)
        lengths.append(len(tokens))
        for token in tokens:
            index[token].append(i)
    def predict(text):
        tokens = grams(text)
        overlap=Counter(i for token in tokens for i in index[token])
        scores={i:n/(lengths[i]+len(tokens)-n) for i,n in overlap.items()}
        best=max(scores.values(),default=0)
        tied=[labels[i] for i,v in scores.items() if v==best] if best else labels
        return dict(punctuation=majority(patterns.get(marks(text),labels)),
                    known=marks(text) in patterns, trigram=majority(tied),
                    similarity=best,tied=len(tied),exact=text in texts)
    return predict


def build(root):
    check_old()
    require(sha(root/"requests.json")==REQUESTS and
            sha(root/"local-map.json")==load(root/"design.json")["mapping"],"Mapping drift")
    calls = load(root/"requests.json")
    meta = load(OLD/"local-labels.json")
    full = read_rows(OLD/"flash-l4/predictions.jsonl")
    task = {r["row"]:json.loads(calls[r["call"]]["state"])[0]["content"]
            for r in load(root/"local-map.json") if r["arm"]=="task"}
    sets={k:reference(k,meta) for k in LOCKS}
    models={k:match(v) for k,v in sets.items()}
    panels={}
    for panel in ("short","long","independent"):
        source = "short" if panel=="short" else "long"
        predict = models[source]
        cases=[]
        for m in meta:
            if m["panel"]!=panel:
                continue
            i=m["index"]
            cases.append(dict(index=i,gold=m["gold"],request=m["request"],focus=m.get("is_focus"),
                              prior=full[i]["choice"],**predict(task[i])))
        summary=dict(total=len(cases),source=source,training=len(sets[source]),
                     exact=sum(v["exact"] for v in cases),known=sum(v["known"] for v in cases))
        for method in ("punctuation","trigram"):
            groups=defaultdict(list)
            for v in cases:
                groups[v["request"]].append(v[method]==v["gold"])
            summary[method]=dict(correct=sum(v[method]==v["gold"] for v in cases),
                                 whole=sum(all(g) for g in groups.values()),requests=len(groups),
                                 agree=sum(v[method]==v["prior"] for v in cases),
                                 both_wrong=sum(v[method]!=v["gold"] and v["prior"]!=v["gold"] for v in cases),
                                 focus_correct=sum(v[method]==v["gold"] and v["focus"] is True for v in cases))
        print(panel,summary)
        panels[panel]=dict(summary=summary,cases=cases)
    return dict(training=LOCKS,panels=panels)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    write(args.output,build(args.root))
