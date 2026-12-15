import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from enterprise_router.history_baselines import fit_centroid, predict_centroid, state_text


class HistoryBaselineTests(unittest.TestCase):
    def test_history_view_excludes_final_turn_and_fit_uses_train_only(self):
        row = {"state": [{"content": "历史正文"}, {"content": "末轮问题"}], "gold_action": "retrieve"}
        self.assertEqual(state_text(row, "history_only"), "历史正文")
        model = fit_centroid([row], "history_only")
        self.assertNotIn("末轮", json.dumps(model, ensure_ascii=False))
        self.assertIn("历史", json.dumps(model, ensure_ascii=False))

    def test_full_state_and_final_view_are_distinct(self):
        row = {"state": [{"content": "历史正文"}, {"content": "末轮问题"}]}
        self.assertEqual(state_text(row, "final_only"), "末轮问题")
        self.assertEqual(state_text(row, "full_state"), "历史正文\n末轮问题")
        self.assertEqual(state_text(row, "history_only"), "历史正文")

    def test_predict_uses_fixed_label_tie_order(self):
        rows = [{"state": [{"content": "历史"}], "gold_action": "retrieve"}]
        model = fit_centroid(rows, "full_state")
        query = {"state": [{"content": "不同文本"}]}
        self.assertEqual(predict_centroid(model, [query], "full_state"), ["retrieve"])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            state_text({"state": []}, "full_state")
        with self.assertRaises(ValueError):
            state_text({"state": [{"content": "x"}]}, "unknown")
        with self.assertRaises(ValueError):
            fit_centroid([], "full_state")
        with self.assertRaises(ValueError):
            fit_centroid([{"state": [{"content": "历史"}], "gold_action": "unknown"}], "full_state")
        with self.assertRaises(ValueError):
            fit_centroid([{"state": [{"content": "仅末轮"}], "gold_action": "retrieve"}], "history_only")

    def test_replay_manifest_covers_all_prediction_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "HISTORY-REPLAY"
            completed = subprocess.run([
                sys.executable, "scripts/run_thesis_history_baseline.py",
                "--data-dir", "data-v4", "--output", str(output),
            ], check=False, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            for view in ("final_only", "history_only", "full_state"):
                for split in ("validation", "calibration"):
                    self.assertIn(f"runs/{view}-{split}.jsonl", manifest["sha256"])

    def test_single_character_text_is_supported(self):
        rows = [{"state": [{"content": "甲"}], "gold_action": "retrieve"}]
        model = fit_centroid(rows, "full_state")
        self.assertEqual(predict_centroid(model, rows, "full_state"), ["retrieve"])


if __name__ == "__main__":
    unittest.main()
