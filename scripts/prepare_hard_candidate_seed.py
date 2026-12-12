"""Prepare or audit the offline hard seed; never connects to a GPU or API."""
import argparse
import json
from enterprise_router.hard_seed_protocol import prepare_frozen_seed, audit_frozen_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/candidate-router-v1/hard-seed-v1")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    result = (audit_frozen_seed if args.audit else prepare_frozen_seed)(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
