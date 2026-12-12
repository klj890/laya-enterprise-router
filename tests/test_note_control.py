"""Distinguish correct invariance from constant predictions and cross-family leakage."""
from collections import Counter
from pathlib import Path
import sys
import unittest

from scripts.short_evidence_panel import panel


class NoteControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import validate_note_control as study
            cls.study = study
        finally:
            sys.path.pop(0)

    def test_training_supervision_partition_and_offsets(self):
        rows = panel("train")
        groups = self.study.supervision(rows, 71)
        self.assertEqual({k: len(v) for k, v in groups.items()},
                         dict(absent=32, present=32, mixed=64, joint=128, invariant=192))
        self.assertEqual(Counter(groups["joint"]), Counter(groups["absent"] + groups["present"] + groups["mixed"]))
        self.assertEqual(sorted(i for pair in groups["invariant"] for i in pair), list(range(71, 455)))
        for key, expected in (("absent", 0), ("present", 4), ("mixed", 2)):
            for group in groups[key]:
                self.assertEqual(sum(rows[i - 71]["distractor"] for i in group), expected)
                self.assertEqual(len({rows[i - 71]["scenario_family_id"] for i in group}), 1)
        with self.assertRaises(ValueError):
            self.study.supervision(panel("validation"), 0)

    def test_constant_predictions_do_not_pass(self):
        rows = panel("validation")
        metrics = self.study.diagnostics(rows, ["clarify"] * len(rows))
        self.assertEqual(metrics["note"]["changed"], 0)
        self.assertEqual(metrics["note"]["both_correct"], 64)
        self.assertEqual(metrics["four"], {"total": 64, "correct": 0})
        self.assertEqual(metrics["absent_switch"]["both_correct"], 0)
        self.assertEqual(metrics["present_stable"]["both_correct"], 32)

    def test_loss_and_gain_direction_and_missing_match(self):
        rows = panel("validation")[::-1]
        actions = [r["label"] for r in rows]
        self.assertEqual(self.study.diagnostics(rows, actions)["four"]["correct"], 64)
        i, j = next((i, j) for i, j in self.study.note_pairs(rows) if rows[i]["label"] == "skip")
        actions[j] = "retrieve"
        result = self.study.diagnostics(rows, actions)
        self.assertEqual((result["note"]["lost"], result["note"]["gained"], result["four"]["correct"]), (1, 0, 63))
        actions[i], actions[j] = actions[j], actions[i]
        self.assertEqual(self.study.diagnostics(rows, actions)["note"]["gained"], 1)
        with self.assertRaises(ValueError):
            self.study.note_pairs(rows[:-1])
        with self.assertRaises(ValueError):
            self.study.note_pairs(rows + [rows[j]])
