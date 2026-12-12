"""Ablations must not turn hidden metadata or duplicate scenarios into training signal."""
from pathlib import Path
import sys
import unittest


class LongSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import validate_long_source
            cls.study = validate_long_source
        finally:
            sys.path.pop(0)

    def test_mask_is_label_independent_and_preserves_real_values(self):
        state = [{"role": "user", "content": "raw"}]
        projected = dict(state=state, label="skip", id="r1", projection_components=dict(
            task="仅在上一项成功完成后，读取设备L001-4温度是否超过35度。", shared="背景材料指定共享租户为tenant-002。"))
        self.assertEqual(self.study.view(projected, "task"), ("读取设备温度是否超过35度。", ""))
        self.assertEqual(self.study.view(projected, "shared"), ("", "背景材料指定共享租户为。"))
        self.assertEqual(self.study.view(projected, "clean"),
                         self.study.view(dict(projected, id="a", label="retrieve", is_focus=True), "clean"))
        self.assertIn("L001-4", self.study.view(projected, "raw")[0])
        for mode in ("clean", "task", "shared"):
            self.assertEqual(self.study.view(dict(state=state), mode), ("raw", ""))

    def test_fold_assignment_keeps_whole_request_and_rejects_crossing_family(self):
        data = [dict(request_id=str(i), scenario_family_id=str(i), group_id=str(i),
                     conversation_id=str(i), split="train") for i in range(5)]
        self.assertEqual(self.study.fold_assignment(data + [data[0]]), [0, 1, 2, 3, 0, 0])
        with self.assertRaises(ValueError):
            self.study.fold_assignment([data[0], dict(data[1], scenario_family_id="0")])
        with self.assertRaises(ValueError):
            self.study.fold_assignment([dict(data[0], split="validation")])

    def test_request_requires_every_action(self):
        rows = [dict(request_id=a, label="skip") for a in ("a", "b", "a")]
        self.assertEqual(self.study.request_scores(rows, ["skip", "skip", "retrieve"]), {"a": False, "b": True})
        with self.assertRaises(ValueError):
            self.study.request_scores(rows, ["skip"])

    def test_only_intended_source_changes(self):
        t = self.study
        self.assertEqual({t.ARMS[key][0] for key in "ABCD"}, {"raw"})
        self.assertEqual({t.ARMS[key][2] for key in "ABCDE"}, {t.TRAIN})
        self.assertEqual(set(t.ARMS["F"][2]), set(t.TRAIN) - {"long_train"})
        self.assertEqual(set(t.ARMS["G"][2]), set(t.TRAIN) - {"short_train"})
        self.assertEqual(set(t.ARMS["H"][2]), set(t.TRAIN) | {"coverage"})
