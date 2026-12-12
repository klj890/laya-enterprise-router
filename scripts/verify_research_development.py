"""Run the project's regressions without opening frozen calibration/test data."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import unittest


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOTS = (ROOT / "data", ROOT / "data-v2", ROOT / "data-v3", ROOT / "data-v3-long")
RESERVED_FILES = {f"{split}.jsonl" for split in (
    "calibration", "calibration-fit", "calibration-cert", "test", "newtest", "challenge", "shadow-test", "external-test",
)}
HELD_OUT_MODULES = {"test_dataset", "test_dataset_v2"}
HELD_OUT_TESTS = {
    "test_dataset_v3.DatasetV3Tests.test_built_long_requests_cover_unconfounded_task_and_length_buckets",
    "test_dataset_v3.DatasetV3Tests.test_base_and_long_template_families_are_jointly_split_isolated",
    "test_long_task.LongTaskTests.test_frozen_long_fixtures_cover_2_4_8_without_task_loss",
}


def iter_tests(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def reserved_path(value):
    if not isinstance(value, (str, bytes)):
        return None
    filename = Path(os.fsdecode(value))
    if filename.suffix != ".jsonl" and not filename.is_symlink():
        return None
    resolved = filename.resolve()
    if resolved.name in RESERVED_FILES and any(resolved.is_relative_to(root) for root in DATA_ROOTS):
        return resolved.relative_to(ROOT).as_posix()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    blocked = []

    def audit_open(event, arguments):
        if event == "open" and (path := reserved_path(arguments[0])) is not None:
            blocked.append(path)
            raise PermissionError(f"Reserved research partition: {path}")

    sys.addaudithook(audit_open)
    sys.path.insert(0, str(ROOT))
    started = perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    discovered = suite.countTestCases()
    selected = unittest.TestSuite()
    excluded = []
    for test in iter_tests(suite):
        identity = test.id()
        if identity in HELD_OUT_TESTS or identity.split(".", 1)[0] in HELD_OUT_MODULES:
            excluded.append(identity)
        else:
            selected.addTest(test)
    result = unittest.TextTestRunner(verbosity=1).run(selected)
    passed = result.testsRun - sum(map(len, (result.skipped, result.failures, result.errors,
                                         result.expectedFailures, result.unexpectedSuccesses)))
    successful = result.wasSuccessful() and not blocked
    evidence = {"scope": "repository unit tests, excluding cases that directly read reserved split files",
                "process_file_access_guard": "Python open audit hook, repository dataset paths",
                "discovered": discovered, "ran": result.testsRun, "passed": passed,
                "excluded_reserved_split_tests": sorted(excluded), "blocked_file_accesses": blocked,
                "skipped": [{"test": test.id(), "reason": reason} for test, reason in result.skipped],
                "failures": [test.id() for test, _ in result.failures],
                "errors": [test.id() for test, _ in result.errors],
                "expected_failures": [test.id() for test, _ in result.expectedFailures],
                "unexpected_successes": [test.id() for test in result.unexpectedSuccesses],
                "successful": successful, "wall_seconds": perf_counter() - started}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True)
        stream.write("\n")
    raise SystemExit(0 if successful else 1)


if __name__ == "__main__":
    main()
