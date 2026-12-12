"""Numerical and evidence-integrity checks. No reserved inputs or external models."""
from pathlib import Path
import sys
import unittest


class FormulaRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_missing_arguments
            import validate_evidence_gate
            import validate_missing_arguments
            import verify_formula_records
            cls.inv = audit_missing_arguments
            cls.gate = validate_evidence_gate
            cls.missing = validate_missing_arguments
            cls.audit = verify_formula_records
        finally:
            sys.path.pop(0)

    def test_numeric_equations_and_export(self):
        tags, tex = self.audit.formulas()
        self.assertEqual(len(tags), 37)
        self.assertEqual(tex, self.audit.METHODS.with_suffix(".tex").read_text())
        self.assertLess(max(self.audit.algebra()["max_abs_error"].values()), 1e-11)

    def test_cut_ties_and_invalid_support(self):
        selected = self.gate.cut([.2, .5, .8], [True, False, True])
        self.assertEqual(selected, dict(threshold=.65, correct=2, total=3))
        self.assertGreater(self.gate.cut([.7, .7], [True, False])["threshold"], .7)
        for values, labels in [([1], [True]), ([0, float("nan")], [True, False]), ([0], [True, False])]:
            with self.assertRaises(ValueError):
                self.gate.cut(values, labels)

    def test_no_background_and_misaligned_ids(self):
        rows = [dict(id="a", final_action="skip"), dict(id="b", final_action="retrieve")]
        history = [dict(id="a", background=None), dict(id="b", background="clarify")]
        self.assertEqual(self.gate.route(rows, history, [True, True]), ([False, True], ["skip", "clarify"]))
        with self.assertRaises(ValueError):
            self.gate.route(rows, history[::-1], [True, True])

    def test_missing_only_adds_clarify_without_history(self):
        for action in ("skip", "clarify", "retrieve"):
            self.assertEqual(self.missing.intervene(action, True, 10), action)
            self.assertEqual(self.missing.intervene(action, False, -.0001), action)
            self.assertEqual(self.missing.intervene(action, False, 0), "clarify")

    def test_inventory_train_only_and_normalization(self):
        with self.assertRaises(ValueError):
            self.inv.inventory([dict(split="validation")])
        row = dict(state=[dict(role="user", content="A，B？ 12。")])
        self.assertEqual(self.missing.text(row, True), "A B 12")
        self.assertEqual(self.missing.text(row, False), "A，B？ 12。")

    def test_reject_wrong_margin_or_reference(self):
        row = dict(id="a", gold_action="retrieve", final_action="retrieve")
        reference = dict(predictions=[row], use_mask=[False])
        result = dict(predictions=[row], margins=[-.1], newly_clarified={}, history_unchanged=0)
        self.audit.verify_decisions(reference, result)
        for change in [dict(margins=[0.]), dict(margins=[float("nan")]),
                       dict(predictions=[dict(row, id="b")])]:
            with self.assertRaises(ValueError):
                self.audit.verify_decisions(reference, {**result, **change})

    def test_matched_pairs_deduplicate_and_reject_drift(self):
        records = self.audit.read(self.audit.EVIDENCE / "formula-checks-2026-12-12.json")["posthoc_C"]
        rows = records["original_clarify"]["cases"]
        metrics = self.audit.sensitivity(rows)
        self.assertEqual(metrics, records["F33"])
        self.assertEqual(metrics["matched"], self.audit.sensitivity(rows + rows)["matched"])
        with self.assertRaises(ValueError):
            self.audit.sensitivity(rows + [dict(rows[0], margin=rows[0]["margin"]+1)])

