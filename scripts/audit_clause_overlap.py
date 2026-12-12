"""Post hoc short clause reuse, using v3 train and R16 development evidence only."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_context_record import check
from audit_long_studies import verify
from replay_context_studies import ROOT, digest, write
from validate_clause_evidence import clauses, panel_hash, query


def audit():
    data, log = verify("clause-evidence", "")
    path = ROOT / "data-v3/train.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check(panel_hash(rows) == data["inputs"]["data-v3"] and all(r["split"] == "train" for r in rows),
          "Invalid v3 training source")
    seen, templates = defaultdict(Counter), defaultdict(set)
    for row in rows:
        for part in {p.strip() for p in clauses(query(row))}:
            seen[part][row["label"]] += 1
            templates[part].add(row["template_family"])
    reference = data["results"]["full_000"]["short"]["predictions"]
    shared = defaultdict(Counter)
    labels = {k: Counter() for k in ("shared", "novel")}
    scores = {name: {k: Counter() for k in labels} for name in data["results"]}
    cases = []
    for i, (p, parts) in enumerate(zip(reference, data["clauses"]["short"], strict=True)):
        common = sorted({s.strip() for s in parts} & seen.keys())
        name = "shared" if common else "novel"
        gold = p["gold_action"]
        labels[name][gold] += 1
        for s in common:
            shared[s][gold] += 1
        for key, panels in data["results"].items():
            row = panels["short"]["predictions"][i]
            check((row["id"], row["gold_action"]) == (p["id"], gold), "Row drift")
            scores[key][name][gold] += int(gold == row["final_action"])
        cases.append(dict(id=p["id"], gold=gold, common=common))
    summary = {k: {"total": sum(v.values()), "gold": v} for k, v in labels.items()}
    terms = [dict(text=text, validation=shared[text], train=seen[text], templates=sorted(templates[text]))
             for text in sorted(shared, key=lambda s: (-sum(shared[s].values()), s))]
    return dict(scope="Post hoc v3 short train and archived validation",
                code_sha256=digest(Path(__file__)), train_sha256=digest(path), prior_sha256=log["result_sha256"],
                plan_sha256=digest(ROOT / "docs/plans/2026-12-12-clause-overlap.md"),
                all_training_sources_shared=data["overlap"]["short"]["any_shared"],
                summary=summary, correct=scores, training_label_diversity=Counter(len(v["train"]) for v in terms),
                terms=terms, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a = audit()
    write(args.output, a)
    print(a["summary"], a["training_label_diversity"], a["terms"][:2])
