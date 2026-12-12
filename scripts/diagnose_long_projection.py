"""Compare full task projection with a task-only diagnostic on long validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.long_route import classify_request, classify_states
from enterprise_router.protocol import final_action_metrics
from enterprise_router.runtime import load_agent, load_questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data-v3-long"))
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = (args.data_dir / "validation.jsonl").read_bytes()
    rows = [json.loads(line) for line in source.splitlines()]
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Expected validation rows")
    agent = load_agent(args.model, args.device)
    questions = load_questions(args.model / "schema.json")
    records = []
    for row in rows:
        state = row["state"]
        plan = classify_request(agent, questions, state, None, 8)
        if plan["status"] != "classified_structural_only":
            raise ValueError(f"Projection ablation requires complete coverage: {row['id']}")
        task_only = [[*state[:-1], {"role": "user", "content": task["text"]}] for task in plan["tasks"]]
        predictions, _ = classify_states(agent, questions, task_only, None, 8)
        for gold, full, minimal in zip(row["subtasks"], plan["tasks"], predictions, strict=True):
            if any(gold[key] != full[key] for key in ("subtask_id", "text", "source_span", "dependencies")):
                raise ValueError(f"Different task alignment: {row['id']}")
            explicit_tenant = any(constraint.startswith("租户=") for constraint in gold["shared_constraints"])
            records.append({"request_id": row["id"], "subtask_id": gold["subtask_id"],
                            "gold_action": gold["gold_action"], "with_context": full["action"],
                            "without_context": minimal["action"], "explicit_tenant": explicit_tenant,
                            "has_dependencies": bool(gold["dependencies"])})
    subsets = {"all": records,
               "no_explicit_tenant_or_dependency": [row for row in records
                                                     if not row["explicit_tenant"] and not row["has_dependencies"]]}
    report = {
        "scope": "matched validation diagnostic; omission of necessary context remains prohibited",
        "device": str(agent.device), "precision": "fp32", "batch_size": 8,
        "model": str(args.model), "validation_sha256": hashlib.sha256(source).hexdigest(),
        "metrics": {
            subset: {
                mode: final_action_metrics([{**row, "final_action": row[mode]} for row in records_in_subset])
                for mode in ("with_context", "without_context")
            }
            for subset, records_in_subset in subsets.items()
        },
        "predictions": records,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
