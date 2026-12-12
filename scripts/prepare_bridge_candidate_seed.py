"""Prepare or audit the one-off bridge development seed offline."""
import argparse
import json
from enterprise_router.bridge_seed_protocol import prepare_frozen_seed, audit_frozen_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/candidate-router-v1/bridge-seed-v1")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps((audit_frozen_seed if args.audit else prepare_frozen_seed)(args.output), ensure_ascii=False, indent=2))
