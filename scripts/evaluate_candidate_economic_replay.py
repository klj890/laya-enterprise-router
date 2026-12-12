"""Evaluate a frozen selected-vs-fixed paired request replay from local receipts."""

import argparse
import hashlib
import json
from pathlib import Path

from enterprise_router.candidate_shadow import evaluate_economic_replay, evaluate_finalist_replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "receipts", "policy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--finalists", action="store_true", help="Compare two registered finalists to one fixed workflow")
    parser.add_argument("--expected-policy-sha256", help="Independently frozen SHA-256 of the policy file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    if args.finalists and not args.expected_policy_sha256:
        parser.error("Finalist replay requires the independently frozen policy SHA-256")
    policy = args.policy.read_bytes()
    if args.expected_policy_sha256 and hashlib.sha256(policy).hexdigest() != args.expected_policy_sha256:
        parser.error("Policy file differs from the expected SHA-256")
    sources = {"requests": args.requests.read_bytes(), "receipts": args.receipts.read_bytes(), "policy": policy}
    evaluate = evaluate_finalist_replays if args.finalists else evaluate_economic_replay
    report = evaluate(
        [json.loads(line) for line in sources["requests"].splitlines() if line.strip()],
        [json.loads(line) for line in sources["receipts"].splitlines() if line.strip()],
        json.loads(sources["policy"]),
    )
    report["source_sha256"] = {name: hashlib.sha256(raw).hexdigest() for name, raw in sources.items()}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
