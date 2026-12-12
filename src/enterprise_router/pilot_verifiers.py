"""Deterministic strict-JSON verifiers for synthetic candidate outcomes."""
from __future__ import annotations

import json
import math


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate_key")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("nonfinite_number")


def _equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_equal(a, e) for a, e in zip(actual, expected))
    if isinstance(actual, float) and not math.isfinite(actual):
        return False
    return actual == expected


def verify_output(output, verifier, *, truncated=False):
    """Return pass/fail/needs_review; never repairs or extracts malformed JSON."""
    if verifier.get("kind") != "strict_json_exact_v1":
        return {"status": "needs_review", "reason": "unknown_verifier"}
    if truncated:
        return {"status": "fail", "reason": "truncated"}
    if not isinstance(output, str):
        return {"status": "fail", "reason": "output_not_text"}
    try:
        actual = json.loads(output, object_pairs_hook=_pairs, parse_constant=_constant)
    except (ValueError, TypeError):
        return {"status": "fail", "reason": "invalid_json"}
    if not isinstance(actual, dict):
        return {"status": "fail", "reason": "object_required"}
    if not _equal(actual, verifier["expected"]):
        return {"status": "fail", "reason": "answer_or_schema_mismatch"}
    return {"status": "pass", "reason": "exact_schema_and_answer"}
