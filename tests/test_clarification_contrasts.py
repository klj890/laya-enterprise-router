"""Tests of the R13 protocol on numerical fixtures and stored development evidence."""
from pathlib import Path
import sys
import unittest


class ClarificationContrastsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_clarification_contrasts
            import audit_clarification_ranking
            import export_research_equations
            import validate_clarification_contrasts
            cls.audit = audit_clarification_contrasts
            cls.ranking = audit_clarification_ranking
            cls.export = export_research_equations
            cls.study = validate_clarification_contrasts
        finally:
            sys.path.pop(0)

    def test_all_fits_match_augmented_regression(self):
        error = self.audit.fixture()
        self.assertEqual(len(error), 12)
        self.assertLess(max(error.values()), 1e-11)

    def test_strict_order_has_no_half_credit_for_ties(self):
        rank = self.ranking.order([0., 1., 2.], [1., 2.])
        self.assertEqual((rank["higher"], rank["ties"], rank["pairs"]), (1, 2, 6))
        self.assertTrue(self.ranking.order([0., 1.], [1.])["all_negatives_at_least_as_high"])
        self.assertEqual(self.ranking.order([], [0.])["status"], "insufficient_support")
        with self.assertRaises(ValueError):
            self.ranking.distinct([("a", .1), ("a", .2)])

    def test_equation_export_is_in_sync(self):
        saved = self.export.ROOT / "reports/mathematical-methods-r13.tex"
        self.assertEqual(self.export.render(13), saved.read_text())

    def test_pair_integrity(self):
        triple = [dict(split="train", triple="one", label=k) for k in ("skip", "clarify", "retrieve")]
        self.assertEqual(self.study.training_pairs(triple), [(1, 2), (1, 0)])
        for bad in (triple[:-1], triple + [triple[0]], [dict(triple[0], split="validation"), *triple[1:]],
                    [dict(triple[0], triple="two"), *triple[1:]]):
            with self.assertRaises(ValueError):
                self.study.training_pairs(bad)

    def test_routed_uses_existing_action(self):
        scores = dict(pooled=.1, retrieve=-.2, skip=.4)
        self.assertEqual(self.study.decide("routed", "skip", scores), .4)
        self.assertEqual(self.study.decide("routed", "retrieve", scores), -.2)
        self.assertEqual(self.study.decide("routed", "clarify", scores), .1)
        self.assertEqual(self.study.decide("both", "skip", scores), -.2)
        self.assertEqual(self.study.decide("pooled", "retrieve", scores), .1)
        with self.assertRaises(ValueError):
            self.study.decide("routed", "unknown", scores)

    def test_identical_visible_input_is_not_evidence_of_invariance(self):
        source = self.audit.read(self.audit.EVIDENCE / "formula-checks-2026-12-12.json")
        cases = source["posthoc_C"]["original_clarify"]["cases"]
        study = self.audit.read(self.audit.EVIDENCE / "clarification-contrasts-2026-12-12/results.json")
        visible = study["visible_long"]
        audit = self.audit.visible_audit(cases, visible)
        self.assertEqual(audit["matched"]["dependency"], dict(pairs=15, same_input=15))
        self.assertEqual(audit["matched"]["tenant"], dict(pairs=2, same_input=2))
        self.assertEqual(audit["matched"]["record"], dict(pairs=90, same_input=0))
        with self.assertRaises(ValueError):
            self.audit.visible_audit(cases, dict(visible, extra="invalid"))

    def test_strict_comparison_rejects_a_cross_panel_tradeoff(self):
        scores = self.audit.read(self.audit.EVIDENCE / "clarification-contrasts-2026-12-12/results.json")["results"]
        ref = scores["plain_pooled"]
        check = self.audit.compare_arms(scores["combined_routed"], ref)
        self.assertTrue(check["two_panels"])
        self.assertFalse(check["strict"])
        self.assertFalse(self.audit.compare_arms(ref, ref)["strict"])
