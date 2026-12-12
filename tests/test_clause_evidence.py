"""Segmentation, diagnostic support, equation and leakage regressions."""
from pathlib import Path
import sys
import unittest


class ClauseEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_clause_evidence
            import audit_clarification_ceiling
            import export_research_equations
            import validate_clause_evidence
            cls.audit = audit_clause_evidence
            cls.ceiling = audit_clarification_ceiling
            cls.export = export_research_equations
            cls.study = validate_clause_evidence
        finally:
            sys.path.pop(0)

    def test_lossless_quoted_and_nested(self):
        parts = ["甲《题，目》。“乙，丙”", "（丁，戊）！？\n", "己。"]
        text = "".join(parts)
        self.assertEqual(self.study.clauses(text), ["甲《题，目》。", "“乙，丙”（丁，戊）！？\n", "己。"])
        self.assertEqual(self.study.clauses("甲，「乙（丙，丁）？戊」；己。  "), ["甲，", "「乙（丙，丁）？戊」；", "己。  "])
        self.assertEqual(self.study.clauses("甲，， 乙？！  "), ["甲，， ", "乙？！  "])
        with self.assertRaises(ValueError):
            self.study.clauses(" ")

    def test_fragments_are_not_synthetic_labels(self):
        self.assertIsNone(self.study.fragments(["a"]))
        self.assertEqual(self.study.fragments(["a,", "b,", "c"]), ["b,c", "a,b,"])
        out = self.audit.deletion_summary([["a"], ["x,", "y"], ["p,", "q"]], [.1, 0., -.2],
                                          [None, [-.2, .2], [0., -.3]])
        self.assertEqual(out["comparable"], 2)
        self.assertEqual(out["first"]["positive_to_negative"], 1)
        self.assertEqual(out["first"]["negative_to_positive"], 1)
        self.assertAlmostEqual(out["first"]["mean_delta"], 0.)
        self.assertIsNone(self.audit.deletion_summary([["x"]], [.5], [None])["first"]["mean_delta"])
        with self.assertRaises(ValueError):
            self.audit.deletion_summary([["x"]], [.5], [[.1, .2]])

    def test_held_out_template_excluded_from_overlap(self):
        panels = {k: [["z"]] for k in self.study.EVAL}
        panels.update(coverage=[["a,", "b"], ["c,", "d"]], long_train=[["a,", "e"]], **{"data-v3": [["f"]]})
        result = self.study.overlap(panels, [0, 1])
        self.assertEqual(result["fold0"]["any_shared"], 1)
        self.assertEqual(result["fold1"]["any_shared"], 0)
        panels["long"] = [["a,", "b"]]
        with self.assertRaises(ValueError):
            self.study.overlap(panels, [0, 1])

    def test_numeric_and_export(self):
        self.assertLess(max(self.audit.numeric().values()), 1e-10)
        tex = self.export.render(16)
        self.assertEqual(tex.count("\\tag{"), 52)
        self.assertEqual(tex, (self.export.ROOT / "reports/mathematical-methods-r16.tex").read_text())
        self.assertTrue(tex.startswith(self.export.render(15)))

    def test_visible_conflict_and_history_lock(self):
        rows = [dict(id=str(i), request_id="r", gold_action=y, final_action="skip")
                for i, y in enumerate(("skip", "clarify", "clarify"))]
        for r in rows:
            r["execution"] = r["gold_action"]
        base = dict(predictions=rows, total=3, correct=1, use_mask=[False, False, True])
        result = self.ceiling.bounds(base, [["x"]]*3, [None]*3, {})
        self.assertEqual((result["F47_item"], result["F47_request"], result["F48_item"]), (2, 0, 1))
        self.assertEqual(result["conflicts"][0]["loss"], 1)
        split = self.ceiling.bounds(base, [["x"]]*3, [0, 1, 1], {})
        self.assertEqual(split["F48_item"], 2)

    def test_ceiling_against_frozen_protocol(self):
        results = self.ceiling.audit()["panels"]
        self.assertEqual(results["short"]["F47_item"], 143)
        self.assertFalse(results["short"]["witness_gates"]["skip_correct"]["passed"])
        self.assertEqual(results["long"]["F47_request"], 74)
        self.assertTrue(results["long"]["witness_gates"]["long_request_exact_completion_8_tasks"]["passed"])
