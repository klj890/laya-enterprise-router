"""Ablations must remove the requested text and preserve all matched histories."""
from pathlib import Path
import sys
import unittest


class ContextControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import validate_context_controls as controls
            cls.study = controls
        finally:
            sys.path.pop(0)

    def test_component_separation_and_metadata_independence(self):
        t = self.study
        row = dict(state=[{"role": "user", "content": "history"}, {"role": "user", "content": "shared\nquestion"}],
                   projection_components={"shared": "shared", "task": "question"}, label="skip", is_focus=True)
        for view, expected in [("history", ("history\nshared", None)), ("question", ("question", None)),
                               ("joint", ("question", "history\nshared"))]:
            self.assertEqual(t.inputs([row, dict(row, label="retrieve", is_focus=False)], view), [expected] * 2)
        with self.assertRaises(ValueError):
            t.inputs([row], "label")

    def test_one_history_requires_three_correct_answers(self):
        t = self.study
        rows = t.panel("validation")
        same = t.binding_groups(rows, ["clarify"] * len(rows))
        self.assertEqual(same, dict(groups=128, all_correct=0, changed=0))
        self.assertEqual(t.binding_groups(rows, [r["label"] for r in rows])["all_correct"], 128)
        with self.assertRaises(ValueError):
            t.binding_groups(rows[:-1], ["skip"] * (len(rows) - 1))

    def test_same_question_in_every_held_family(self):
        t = self.study
        rows = t.examples()
        self.assertEqual(len(set(t.inputs(rows, "question"))), 42)
        self.assertEqual(len(set(t.inputs(rows, "history"))), 108)
