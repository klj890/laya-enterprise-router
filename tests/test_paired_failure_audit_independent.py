"""Independent read-only checks of the paired failure review evidence."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from enterprise_router.paired_failure_audit import load_bundle, write_bundle
from enterprise_router.public_benchmark_protocol import verify
from langdetect import DetectorFactory


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
FOUR = ROOT / "reports/evidence/public-screen-v4b-batch8-4b-quality-v1"
NINE = ROOT / "reports/evidence/paired-screen-next-v1/run"
V5B = ROOT / "reports/evidence/public-screen-v5b-batch8-9b-feasibility-v1"
AUDIT = ROOT / "reports/evidence/paired-failure-audit-v1"


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _digest(value: object) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


class IndependentPairedFailureAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary, cls.review = load_bundle(AUDIT, DATASET, FOUR, NINE, V5B)

    def test_all_review_rows_are_bound_to_original_inputs_and_outputs(self) -> None:
        requests = _rows(DATASET / "requests.jsonl")
        verifiers = _rows(DATASET / "verifiers.jsonl")
        four_plan = _json(FOUR / "plan.json")
        nine_plan = _json(NINE / "plan.json")
        four = {row["sequence_index"]: row for row in _rows(FOUR / "outcomes.jsonl")}
        nine = {row["sequence_index"]: row for row in _rows(NINE / "outcomes.jsonl")}

        self.assertEqual(set(four), set(range(120)))
        self.assertEqual(set(nine), set(range(120)))
        self.assertEqual(len(self.review), 39)
        self.assertEqual([row["sequence_index"] for row in self.review],
                         [i for i in range(120) if not four[i]["pass"] and not nine[i]["pass"]])
        self.assertEqual(Counter(row["failure_pair"] for row in self.review), {
            "truncation/truncation": 18,
            "strict_mismatch/strict_mismatch": 20,
            "truncation/strict_mismatch": 1,
        })
        self.assertEqual(Counter(row["source_id"] for row in self.review), {
            "bbh": 19, "gsm8k": 16, "ifeval": 4,
        })
        self.assertEqual(self.summary["four_pass_count"], 67)
        self.assertEqual(self.summary["nine_pass_count"], 68)
        self.assertEqual(self.summary["oracle_pass_count"], 81)

        for row in self.review:
            i = row["sequence_index"]
            request, verifier = requests[i], verifiers[i]
            self.assertEqual(row["request_id"], request["request_id"])
            self.assertEqual(row["request_state"], request["state"])
            self.assertEqual(row["request_sha256"], _digest(request))
            self.assertEqual(row["verifier"], verifier)
            self.assertEqual(row["verifier_sha256"], _digest(verifier))
            self.assertEqual(four_plan["requests"][i]["max_new_tokens"],
                             nine_plan["requests"][i]["max_new_tokens"])
            self.assertEqual(row["max_new_tokens"],
                             four_plan["requests"][i]["max_new_tokens"])
            self.assertEqual(verifier["request_id"], request["request_id"])
            for key, original in (("four", four[i]), ("nine", nine[i])):
                candidate = row[key]
                self.assertEqual(candidate["outcome_sha256"], _digest(original))
                self.assertEqual(candidate["response"], original["response"])
                self.assertEqual(candidate["response_sha256"],
                                 hashlib.sha256(original["response"].encode()).hexdigest())
                self.assertEqual(candidate["finish_reason"], original["finish_reason"])
                self.assertEqual(candidate["failure_type"], original["failure_type"])
                self.assertEqual(candidate["usage"], original["usage"])
                self.assertLessEqual(candidate["usage"]["output_tokens"],
                                     row["max_new_tokens"])
                self.assertEqual(original["truncated"], original["finish_reason"] == "length")
                if not original["truncated"]:
                    self.assertFalse(verify(verifier, original["response"],
                                            DATASET / "sources/ifeval"))
            self.assertEqual(row["review_status"], "pending_human")
            self.assertIsNone(row["review_category"])
            self.assertIsNone(row["review_note"])

    def test_independent_official_score_replay_for_all_240_outcomes(self) -> None:
        DetectorFactory.seed = 20260929
        verifiers = _rows(DATASET / "verifiers.jsonl")
        for evidence, candidate in ((FOUR, "4b"), (NINE, "9b")):
            rows = _rows(evidence / "outcomes.jsonl")
            self.assertEqual(len(rows), 120)
            direct_passes = 0
            for row in rows:
                i = row["sequence_index"]
                self.assertEqual(row["candidate"], candidate)
                self.assertEqual(row["request_id"], verifiers[i]["request_id"])
                if row["truncated"]:
                    self.assertFalse(row["pass"])
                    self.assertEqual(row["failure_type"], "truncation")
                    continue
                passed = bool(verify(verifiers[i], row["response"],
                                     DATASET / "sources/ifeval"))
                self.assertEqual(row["pass"], passed)
                self.assertEqual(row["failure_type"],
                                 None if passed else "strict_mismatch")
                direct_passes += int(passed)
            self.assertEqual(direct_passes, {"4b": 67, "9b": 68}[candidate])

    def test_review_response_tamper_rejected_even_if_own_hashes_are_updated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "audit"
            shutil.copytree(AUDIT, bundle)
            path = bundle / "review.jsonl"
            rows = _rows(path)
            rows[0]["four"]["response"] += " tampered"
            rows[0]["four"]["response_sha256"] = hashlib.sha256(
                rows[0]["four"]["response"].encode()).hexdigest()
            path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")) + "\n" for row in rows))
            summary_path = bundle / "summary.json"
            summary = _json(summary_path)
            summary["review_jsonl_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            summary_path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "content drift"):
                load_bundle(bundle, DATASET, FOUR, NINE, V5B)

    def test_missing_review_file_and_upstream_outcome_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "audit"
            shutil.copytree(AUDIT, bundle)
            (bundle / "review.jsonl").unlink()
            with self.assertRaises(ValueError):
                load_bundle(bundle, DATASET, FOUR, NINE, V5B)

            nine_copy = Path(temp) / "nine"
            shutil.copytree(NINE, nine_copy)
            (nine_copy / "outcomes.jsonl").unlink()
            with self.assertRaises(ValueError):
                load_bundle(AUDIT, DATASET, FOUR, nine_copy, V5B)

    def test_upstream_tamper_and_existing_output_refused(self) -> None:
        original_hashes = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (AUDIT / "review.jsonl", AUDIT / "summary.json",
                         FOUR / "outcomes.jsonl", NINE / "outcomes.jsonl")
        }
        with self.assertRaisesRegex(ValueError, "already exists"):
            write_bundle(AUDIT, self.summary, self.review)
        with tempfile.TemporaryDirectory() as temp:
            nine_copy = Path(temp) / "nine"
            shutil.copytree(NINE, nine_copy)
            path = nine_copy / "outcomes.jsonl"
            altered = path.read_text().replace('"candidate":"9b"',
                                               '"candidate":"4b"', 1)
            self.assertNotEqual(altered, path.read_text())
            path.write_text(altered)
            with self.assertRaises(ValueError):
                load_bundle(AUDIT, DATASET, FOUR, nine_copy, V5B)
        for path, expected_hash in original_hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected_hash)


if __name__ == "__main__":
    unittest.main()
