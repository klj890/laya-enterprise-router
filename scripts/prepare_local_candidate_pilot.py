"""Build an offline L0 review draft and a separate train-only smoke list."""
import argparse
import json

from enterprise_router.local_pilot import prepare_local_pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/candidate-router-v1")
    parser.add_argument("--output", default="data/candidate-router-v1/pilot-local-v1")
    parser.add_argument("--train-target", type=int, default=240)
    parser.add_argument("--validation-target", type=int, default=60)
    args = parser.parse_args()
    result = prepare_local_pilot(args.input, args.output,
                                 {"train": args.train_target, "validation": args.validation_target})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
