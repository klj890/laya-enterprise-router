"""Record per-constraint checker outcomes for the four IFEval joint failures."""
import argparse
import json
from pathlib import Path

from enterprise_router.public_benchmark_protocol import official_modules, read_rows, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    bundle = root / "reports/evidence/paired-failure-audit-v1/review.jsonl"
    checker = root / "data/candidate-router-v1/public-screen-v1/sources/ifeval"
    library, _ = official_modules(checker)
    traces = []
    for row in read_rows(bundle):
        if row["source_id"] != "ifeval":
            continue
        record = row["verifier"]["original_record"]
        example = library.InputExample(**{key: record[key] for key in ("key", "instruction_id_list", "prompt", "kwargs")})
        sides = {}
        for name in ("four", "nine"):
            original = row[name]
            checked = library.test_instruction_following_strict(example, {record["prompt"]: original["response"]})
            sides[name] = {
                "finish_reason": original["finish_reason"], "response_sha256": original["response_sha256"],
                "constraints": [{"instruction_id": key, "passed": passed}
                                for key, passed in zip(example.instruction_id_list, checked.follow_instruction_list, strict=True)],
                "original_failure": original["failure_type"],
            }
        traces.append({"request_id": row["request_id"], "sequence_index": row["sequence_index"],
                       "review_status": "pending_human", "results": sides})
    if len(traces) != 4:
        raise ValueError("Expected four IFEval failures from the frozen bundle")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"scope": "mechanical checker traces; original outcomes unchanged",
                   "bundle_sha256": sha(bundle), "traces": traces}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
