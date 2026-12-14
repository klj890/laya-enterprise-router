"""Post hoc F81, replaying every N case, including those lacking a selection."""
import argparse
from pathlib import Path

from audit_object_isolation import audit, pick, read_rows, load, require, write
from object_isolation_metrics import decision, score


def ranking(root):
    results = audit(root)
    data = read_rows(root / "r26/predictions.jsonl")
    refs = [r for r in load(root / "local-map.json") if "oracle" in r]
    out = {}
    for rev, order in enumerate(("normal", "reverse")):
        original = results["orders"][order]["N_dev"]["records"]["full"]
        unique, records = {}, []
        for ref, base in zip(refs, original, strict=True):
            q = ref["orders"][rev]
            require(base["index"] == ref["index"] and ref["oracle"].bit_count() <= 1,
                    "Invalid N mapping")
            scores = [data[j]["p"]["yes"] for j in q["gates"]]
            best = max(range(len(scores)), key=scores.__getitem__)
            call = q["selector"][1 << best]
            obj = pick(data[call]["choice"])
            for i, j in enumerate(q["gates"]):
                positive = bool(ref["oracle"] & (1 << i))
                require(unique.setdefault(j, positive) == positive, "Conflicting roles")
            record = {k: base[k] for k in ("index", "id", "family", "variant", "target",
                                           "valid", "gold", "rules")}
            records.append(dict(record, scores=scores, mask=1 << best, oracle=ref["oracle"],
                                tied=scores.count(scores[best]) > 1, selector=call,
                                object=obj, action=decision(obj, base["rules"])))
        groups = {}
        for positive, name in ((True, "positive"), (False, "negative")):
            values = [data[j] for j, role in unique.items() if role == positive]
            scores = [v["p"]["yes"] for v in values]
            groups[name] = dict(n=len(values), low=min(scores), high=max(scores),
                                kept=sum(v["choice"] == "yes" for v in values))
        pos = [data[j]["p"]["yes"] for j in unique if unique[j]]
        neg = [data[j]["p"]["yes"] for j in unique if not unique[j]]
        auc = sum((a > b) + .5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
        out[order] = dict(groups=groups, auc=auc, tied=sum(r["tied"] for r in records),
                          present=sum(bool(r["oracle"]) for r in records),
                          first=sum(r["mask"] == r["oracle"] for r in records),
                          metrics=score(records), records=records)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, ranking(args.root))
