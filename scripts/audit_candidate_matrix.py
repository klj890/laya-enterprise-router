"""Audit a candidate matrix without running models or reading held-out partitions."""
import argparse
import json
from pathlib import Path

from enterprise_router.candidate_dataset import read_jsonl
from enterprise_router.candidate_matrix import inspect_matrix
from enterprise_router.public_benchmark_protocol import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--verifiers", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--oracle-floor", type=float, help="Compare the bounds with a previously frozen quality floor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    result = inspect_matrix(read_jsonl(args.requests), read_jsonl(args.outcomes), read_jsonl(args.verifiers),
                            catalog["execution_policy"], minimum_oracle_rate=args.oracle_floor)
    result["input_sha256"] = {name: sha(getattr(args, name)) for name in ("catalog", "requests", "outcomes", "verifiers")}
    result["catalog_execution_ready"] = catalog["execution_gates"]["execution_ready"]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
