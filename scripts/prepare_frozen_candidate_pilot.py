#!/usr/bin/env python3
"""Generate immutable synthetic seed; no input dataset paths are accepted."""
import argparse
import json

from enterprise_router.pilot_protocol import prepare_frozen_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_frozen_seed(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
