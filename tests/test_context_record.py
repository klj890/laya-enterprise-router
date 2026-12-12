"""Checks for replay and independent recount, including same-score prediction swaps."""
from pathlib import Path
import sys
import unittest


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_context_record
            cls.audit = audit_context_record
        finally:
            sys.path.pop(0)

    def test_ignore_timing_only(self):
        a = {"timing_seconds": {"load": 1}, "results": {"arm": {"data": {"predictions": [1, 0]}}}}
        self.assertEqual(self.audit.compare(a, dict(a, timing_seconds={"load": 2})), 2)
        with self.assertRaises(ValueError):
            self.audit.compare(a, dict(a, results={"arm": {"data": {"predictions": [0, 1]}}}))
        with self.assertRaises(ValueError):
            self.audit.compare(a, dict(a, code_sha256="changed"))

    def test_recount_detects_request_errors(self):
        rows = [dict(id=str(n), request_id="x", execution="direct", gold_action="skip", final_action=a)
                for n, a in enumerate(("skip", "retrieve"))]
        score = dict(predictions=rows, total=2, correct=1, by_execution={"direct": {"correct": 1, "total": 2}},
                     request_completion={"2": {"total": 1, "correct": 0}})
        counts = self.audit.recount(score)
        self.assertEqual(counts["matrix_gold_by_prediction"]["skip"]["retrieve"], 1)
        score["request_completion"]["2"]["correct"] = 1
        with self.assertRaisesRegex(ValueError, "Completion drift"):
            self.audit.recount(score)

    def test_recompute_interventions_by_id(self):
        rows = self.audit.panel("validation")[:12]
        predictions = [dict(id=r["id"], gold_action=r["label"], final_action=r["label"]) for r in reversed(rows)]
        diagnosis = dict(note=dict(total=6, lost=0, gained=0, changed=0, both_correct=6),
                         four=dict(total=2, correct=2))
        for flag in ("absent", "present"):
            diagnosis[flag + "_switch"] = dict(total=2, both_correct=2, changed=2)
            diagnosis[flag + "_stable"] = dict(total=1, both_correct=1, changed=0)
        results = {"arm": {"binding": dict(predictions=predictions, diagnostics=diagnosis)}}
        self.assertEqual(len(self.audit.ledger(rows, results, "binding")), 6)
        diagnosis["four"]["correct"] = 1
        with self.assertRaisesRegex(ValueError, "contrast mismatch"):
            self.audit.ledger(rows, results, "binding")
