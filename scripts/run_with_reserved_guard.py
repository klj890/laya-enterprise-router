"""Run an enterprise_router module with reserved-input file access auditing."""
from __future__ import annotations

import argparse
import runpy
import sys

from enterprise_router.thesis_evidence import install_reserved_input_guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", required=True)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    install_reserved_input_guard()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    sys.argv = [args.module, *arguments]
    runpy.run_module(args.module, run_name="__main__")


if __name__ == "__main__":
    main()
