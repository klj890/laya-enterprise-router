"""Flag lexical near duplicates against frozen candidate development requests."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from enterprise_router.candidate_data import SPLITS, normalized_state
from enterprise_router.candidate_dataset import read_jsonl
from enterprise_router.candidate_pool_isolation import LEGACY_REQUESTS, audit_directory_inputs


def shingles(row):
    text = normalized_state(row["state"])
    return {text[index:index + 5] for index in range(len(text) - 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/candidate-router-v1"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary, decisions = audit_directory_inputs(args.root)
    decisions = {row["request_id"]: row for row in decisions}
    legacy = [(name, row["request_id"], shingles(row)) for name in LEGACY_REQUESTS
              for row in read_jsonl(args.root / name)]
    threshold = .80
    reviewed = Counter()
    flags = []
    for split in SPLITS:
        for row in read_jsonl(args.root / "requests" / f"{split}.jsonl"):
            decision = decisions[row["request_id"]]
            if decision["decision"] != "no_known_overlap":
                continue
            terms = shingles(row)
            reviewed[split] += 1
            for filename, legacy_id, reference in legacy:
                smaller = min(len(terms), len(reference))
                larger = max(len(terms), len(reference))
                if not larger or smaller / larger < threshold:
                    continue
                overlap = len(terms & reference)
                score = overlap / (len(terms) + len(reference) - overlap)
                if score >= threshold:
                    flags.append({"request_id": row["request_id"], "split": split,
                                  "component_digest": decision["component_digest"],
                                  "legacy_file": filename, "legacy_request_id": legacy_id,
                                  "jaccard": score})
    result = {
        "scope": "mechanical lexical review lead; no semantic certification or outcome labels",
        "shingle_width": 5, "jaccard_minimum": threshold,
        "input_sha256": summary["input_sha256"],
        "previously_excluded_rows": summary["decision_counts"]["excluded_known_overlap"],
        "reviewed_by_split": reviewed, "legacy_rows": len(legacy),
        "flagged_requests": len({row["request_id"] for row in flags}), "flags": flags,
        "semantic_independence": "unverified", "training_ready": False,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
