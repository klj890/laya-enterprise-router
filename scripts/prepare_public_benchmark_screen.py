"""Prepare frozen public screening data without model or GPU calls."""
import argparse
from enterprise_router.public_benchmark_protocol import prepare, canonical

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ifeval-root", required=True)
    parser.add_argument("--gsm-root", required=True)
    parser.add_argument("--bbh-root", required=True)
    parser.add_argument("--candidate-pool", default="data/candidate-router-v1")
    parser.add_argument("--output", default="data/candidate-router-v1/public-screen-v1")
    print(canonical(prepare(**vars(parser.parse_args()))))
