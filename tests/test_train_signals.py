"""Independent controls for the train-only shortcut audit."""
from pathlib import Path
import sys
import unittest

from scripts.short_evidence_panel import panel


class TrainSignalsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_train_signals
            cls.audit = audit_train_signals
        finally:
            sys.path.pop(0)

    def test_signal_ignores_text_and_internal_metadata(self):
        row = panel("train")[0]
        a = {**row, "state": [{"role": "user", "content": "算法-对象，甲？"}]}
        b = {**row, "id": "another", "label": "skip", "state": [{"role": "user", "content": "你-我，700？"}]}
        self.assertEqual(self.audit.signal(a, "punctuation"), "-，？")
        self.assertEqual(self.audit.signal(a, "joint"), self.audit.signal(b, "joint"))
        self.assertEqual(self.audit.signal(a, "final_punctuation"), "？")

    def test_unseen_signal_falls_back_to_training_prior(self):
        rows = [{"state": [{"role": "user", "content": mark}], "label": label}
                for mark, label in zip("，。？！", ["skip", "retrieve", "retrieve", "retrieve"], strict=True)]
        result = self.audit.held_out_counts(rows, list(range(4)), "punctuation")
        self.assertEqual(result["unseen"], 4)
        self.assertEqual(result["correct"], 3)

    def test_train_only_and_group_leaks(self):
        train = panel("train")
        for key in ("request_id", "conversation_id", "group_id", "state"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.audit.inspect_train([train[0], {**train[-1], key: train[0][key]}])
        with self.assertRaisesRegex(ValueError, "train request"):
            self.audit.inspect_train(panel("validation"))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.audit.inspect_train([train[0], {**train[0], "label": "clarify"}])

    def test_binding_counts_and_stability(self):
        data = panel("train")
        forward = self.audit.inspect_train(data)
        self.assertEqual(forward, self.audit.inspect_train(data[::-1]))
        self.assertEqual(forward["stable_families"], 32)
        self.assertEqual(forward["switch_families"], 32)
        self.assertEqual(forward["probes"]["joint"]["total"], len(data))
