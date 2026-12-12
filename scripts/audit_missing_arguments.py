"""Inventory existing train-only clarification evidence, without feeding keywords to a model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from long_training_coverage import development_rows
from short_evidence_panel import panel
from validate_context_transfer import ROOT, digest, examples, panel_hash

PLAN = ROOT / "docs/plans/2026-12-12-missing-arguments.md"
BROAD = re.compile(r"时间|时段|时区|日期|周期|起止|窗口|期间|截止|何时|几点|哪天|多久")
NARROW = re.compile(r"起止|开始时间|结束时间|查询时段|时间区间|时间段|统计期间|时间范围|对比.{0,8}周期|查询周期|维护窗口")


def inventory(rows):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Training rows only")
    subset = [r for r in rows if r["label"] == "clarify"]
    def kind(r):
        return r.get("template_family") or r.get("reason_type") or r.get("source_group") or r["group_id"]
    terms = Counter()
    examples = []
    broad = Counter()
    for row in subset:
        q = row["state"][-1]["content"]
        terms.update(set(BROAD.findall(q)))
        if BROAD.search(q):
            broad[kind(row)] += 1
        if NARROW.search(q):
            examples.append(dict(id=row["id"], group=row["group_id"], kind=kind(row), question=q))
    return dict(total=len(rows), clarify=len(subset), groups=len({r["group_id"] for r in subset}),
                kinds=Counter(map(kind, subset)), broad_rows=sum(broad.values()), broad_by_kind=broad,
                broad_by_term=terms, narrow_rows=len(examples), narrow_matches=examples)


def load_source(name):
    if name not in ("data", "data-v2", "data-v3", "data-v3-long"):
        raise ValueError("Unknown training source")
    rows = list(map(json.loads, (ROOT / name / "train.jsonl").read_text().splitlines()))
    if name != "data-v3-long":
        return rows
    return [dict(id=r["id"] + ":" + t["subtask_id"], group_id=r["group_id"], split=r["split"],
                 label=t["gold_action"], template_family=t["task_template_family"],
                 state=[dict(role="user", content=t["text"])]) for r in rows for t in r["subtasks"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected fresh path")
    sources = {k: load_source(k) for k in ("data", "data-v2", "data-v3", "data-v3-long")}
    sources.update(coverage=list(development_rows()), contexts=[dict(r, source_group=r["source"]) for r in examples()],
                   binding=[dict(r, source_group="unselected_object") for r in panel("train")])
    results = {k: inventory(v) for k, v in sources.items()}
    report = dict(scope="Train only. Keyword retrieval is not an exhaustive semantic judgment.",
                  code_sha256=digest(Path(__file__)), plan_sha256=digest(PLAN),
                  broad=BROAD.pattern, narrow=NARROW.pattern, inputs={k: panel_hash(v) for k, v in sources.items()},
                  results=results)
    with args.output.open("x") as f:
        json.dump(report, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    for name, r in results.items():
        print(name, r["total"], r["clarify"], r["groups"], r["broad_rows"], r["narrow_rows"])


if __name__ == "__main__":
    main()
