"""Prepare an offline request pool without outcomes or model calls."""
import argparse
import json

from enterprise_router.candidate_dataset import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-v3", default="data-v3")
    parser.add_argument("--ifeval-input", required=True)
    parser.add_argument("--followbench-root", required=True)
    parser.add_argument("--output", default="data/candidate-router-v1")
    args = parser.parse_args()
    print(json.dumps(prepare(args.data_v3, args.ifeval_input, args.followbench_root, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
