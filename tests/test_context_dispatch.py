"""Test the evidence guard, training-only fit, and action precedence."""
from pathlib import Path
import sys
import unittest


class ContextDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import validate_context_dispatch
            cls.t = validate_context_dispatch
        finally:
            sys.path.pop(0)

    def test_background_controls_do_not_strip_other_rule_lines(self):
        def row(text):
            return dict(split="train", state=[dict(role="user", content="x")],
                        projection_components=dict(task="q", shared=text))
        common = self.t.constant_lines([row("tenant-123。\n规则甲"), row("tenant-821。\n规则乙")])
        self.assertEqual(common, {"。"})
        self.assertEqual(self.t.history(row("tenant-899。\n规则甲"), common), "规则甲")
        self.assertEqual(self.t.history(row("tenant-112。"), common), "")
        self.assertEqual(self.t.history(dict(state=[dict(role="user", content="。"), dict(role="user", content="q")]), common), "。")
        with self.assertRaises(ValueError):
            self.t.constant_lines([dict(row("x"), split="validation")])

    def test_impact_is_train_only_and_not_focus_metadata(self):
        def row(i, label):
            return dict(split="train", scenario_family_id="f", projected_subtask_id=i, label=label, is_focus=False)
        rows = [row(1, "retrieve"), row(1, "skip"), row(2, "clarify"), row(2, "clarify")]
        self.assertEqual(self.t.training_impact(rows).tolist(), [True, True, False, False])
        with self.assertRaises(ValueError):
            self.t.training_impact([dict(rows[0], split="validation")])

    def test_route_requires_both_relevance_and_history(self):
        for keep, context in ((False, "retrieve"), (True, None)):
            choices = self.t.combine("skip", "clarify", keep, context)
            self.assertEqual((choices["ridge_history"], choices["union_history"]), ("skip", "clarify"))
        choices = self.t.combine("skip", "clarify", True, "retrieve")
        self.assertEqual((choices["ridge_history"], choices["union_history"]), ("retrieve", "retrieve"))
        self.assertEqual(self.t.combine("clarify", "skip", False, None)["union"], "clarify")
