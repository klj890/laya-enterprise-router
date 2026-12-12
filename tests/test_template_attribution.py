"""R14–15 numerical checks and leakage controls. No encoder or sealed partition."""
from pathlib import Path
import sys
import unittest
import numpy as np


class TemplateAttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_template_attribution
            import audit_class_balance
            import validate_template_attribution
            import export_research_equations
            cls.r14 = audit_template_attribution
            cls.r15 = audit_class_balance
            cls.study = validate_template_attribution
            cls.export = export_research_equations
        finally:
            sys.path.pop(0)

    def test_equation_fixtures(self):
        self.assertLess(max(self.r14.fixture().values()), 1e-10)
        self.assertLess(max(self.r15.numerical().values()), 1e-10)

    def test_positive_mass_and_half_changes_only_target_class(self):
        rows = [dict(template=k, label=y, split="train") for k, y in
                (("a/X", "clarify"), ("a/Y", "clarify"), ("b/Z", "skip"), ("a/W", "retrieve"))]
        w, _ = self.study.weights(rows, half="a/X")
        np.testing.assert_allclose(w, [1/6, 1/3, 1/4, 1/4])
        with self.assertRaises(ValueError):
            self.study.weights(rows, half="absent")
        for bad in [rows[:2], [dict(rows[0], split="validation"), *rows[1:]],
                    rows+[dict(rows[0], label="skip")]]:
            with self.assertRaises(ValueError):
                self.study.weights(bad)

    def test_f43_is_signed_and_requires_every_cell(self):
        table = {}
        for k in self.r15.CELLS:
            a, b, c = map(int, k)
            table[k] = 7+2*a-5*b+4*a*b*c
        self.assertEqual(self.r15.contrasts(table), dict(positive=3., negative=-4.,
                         interaction_without_variance=0, interaction_with_variance=4))
        del table["100"]
        with self.assertRaises(ValueError):
            self.r15.contrasts(table)

    def test_half_weight_replay_keeps_history_and_threshold_tie(self):
        rows = [dict(id=str(i), request_id="r", gold_action="skip", final_action="skip", execution="direct")
                for i in (1, 2)]
        base = dict(predictions=rows, use_mask=[True, False], total=2)
        score = self.r14.rescore(base, base, [1, 0])
        self.assertEqual(score["changes"]["lost"], ["2"])
        self.assertEqual(score["changes"]["request_losses"], ["r"])
        with self.assertRaises(ValueError):
            self.r14.rescore(base, base, [0, float("nan")])

    def test_tex_edition_includes_all_numbered_formulas(self):
        current = self.export.render(15)
        self.assertEqual(current.count("\\tag{"), 47)
        self.assertEqual(current, (self.export.ROOT / "reports/mathematical-methods-r15.tex").read_text())
        self.assertTrue(current.startswith(self.export.render(13)))
