"""Read-only train coverage of both directions of evidence/question dependence."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import unicodedata

from transformers import AutoTokenizer

from enterprise_router.runtime import LABELS, read_rows
from project_long_training import project
from short_evidence_panel import panel
from validate_cached_semantic_encoder import task_and_evidence
from validate_context_transfer import ROOT, MODEL, examples, digest, panel_hash


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def coverage(rows):
    families = defaultdict(dict)
    questions, histories = defaultdict(Counter), defaultdict(Counter)
    records, owners = [], {}
    for row in rows:
        if row["split"] != "train" or row["label"] not in LABELS or row["state"][-1]["role"] != "user":
            raise ValueError("Expected labelled training requests only")
        family = row["scenario_family_id"]
        q, h = map(normalize, task_and_evidence(row))
        if not q or not family:
            raise ValueError("Missing question or family")
        for field in ("request_id", "conversation_id", "group_id"):
            if not row[field] or owners.setdefault((field, row[field]), family) != family:
                raise ValueError("Identity crosses training families")
        action = row["label"]
        if owners.setdefault(("input", q, h), action) != action:
            raise ValueError("Conflicting labels for a visible input")
        families[family][q, h] = action
        questions[q][action] += 1
        histories[h][action] += 1
        records.append((family, (q, h), row["expected_execution"]))

    def count(cells):
        hits = [(f, kind) for f, cell, kind in records if (f, cell) in cells]
        return dict(families=len({f for f, _ in hits}), rows=len(hits), executions=Counter(k for _, k in hits))

    across_h, across_q, squares = set(), set(), set()
    for family, grid in families.items():
        by_question, by_history = defaultdict(set), defaultdict(set)
        for (q, h), action in grid.items():
            by_question[q].add(action)
            if h:
                by_history[h].add(action)
        for q, h in grid:
            if len(by_question[q]) > 1:
                across_h.add((family, (q, h)))
            if h and len(by_history[h]) > 1:
                across_q.add((family, (q, h)))
        for h1, h2 in combinations(by_history, 2):
            changed = [q for q in by_question if (q, h1) in grid and (q, h2) in grid
                       and grid[q, h1] != grid[q, h2]]
            for q1, q2 in combinations(changed, 2):
                if all(grid[q1, h] != grid[q2, h] for h in (h1, h2)):
                    squares.update((family, (q, h)) for q in (q1, q2) for h in (h1, h2))
    return dict(rows=len(records), families=len(families), fixed_question=count(across_h),
                fixed_nonempty_history=count(across_q), both=count(across_h & across_q),
                complete_cross=count(squares), executions=Counter(k for _, _, k in records),
                question_lookup_ceiling=sum(max(c.values()) for c in questions.values()),
                history_lookup_ceiling=sum(max(c.values()) for c in histories.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("New evidence file required")
    tok = AutoTokenizer.from_pretrained(MODEL / "tokenizer", local_files_only=True)
    short = read_rows(ROOT / "data-v3/train.jsonl", "train")
    long = [r for line in (ROOT / "data-v3-long/train.jsonl").read_text().splitlines()
            for r in project(json.loads(line), "train", tok, include_components=True)]
    sources = dict(short=short, long=long, contexts=examples(), binding=panel("train"))
    results = {k: coverage(v) for k, v in sources.items()}
    report = dict(scope="Train only. Lookup ceilings are in-sample. No examples generated or filtered.",
                  plan_sha256=digest(ROOT / "docs/plans/2026-12-12-context-coverage.md"),
                  code_sha256=digest(Path(__file__)), sources={k: panel_hash(v) for k, v in sources.items()},
                  results=results)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    for key, v in results.items():
        print(key, v["rows"], v["families"], [v[s]["families"] for s in
              ("fixed_question", "fixed_nonempty_history", "both", "complete_cross")], v["complete_cross"])


if __name__ == "__main__":
    main()
